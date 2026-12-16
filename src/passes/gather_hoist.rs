//! Hoist indirect gathers (`tl.load(x_ptr + tl.load(idx_ptr + offs))`) out of the kernel.
//!
//! A TPU kernel can only load statically addressed blocks, so the lookup runs in JAX before
//! `pl.pallas_call`. The kernel then reads its result as an ordinary input, tiled exactly like the
//! index array it came from. Gathers that do not fit are left alone, and affine recovery rejects
//! them.

use crate::codegen::pallas::trace_pointer_origins;
use crate::ir::{Gather, Inst, Kernel, KernelParam, Op, ParamKind, ValueId};
use std::collections::{HashMap, HashSet};

/// The index expression of a gather, and the index loads it is computed from.
#[derive(Default)]
struct IndexExpr {
    sources: Vec<String>,
    /// Pointer operand of the first index load; every other one must be tiled identically.
    tile_ptr: Option<ValueId>,
}

pub fn hoist_gathers(kernel: &Kernel) -> Kernel {
    let mut out = kernel.clone();
    let mut pass = Hoist {
        next_id: max_id(&kernel.body) + 1,
        defs: HashMap::new(),
        ptr_params: kernel
            .params
            .iter()
            .filter(|p| matches!(p.kind, ParamKind::Pointer { .. }))
            .map(|p| p.name.clone())
            .collect(),
        written: HashSet::new(),
        gathers: Vec::new(),
        params: Vec::new(),
    };
    collect_written(
        &kernel.body,
        &trace_pointer_origins(kernel),
        &mut pass.written,
    );
    let mut body = Vec::with_capacity(kernel.body.len());
    for inst in &kernel.body {
        let mut inst = inst.clone();
        if let Op::Load { ptr, mask, .. } = inst.op {
            if let Some(new_ptr) = pass.hoist(ptr, mask, &inst, &mut body) {
                if let Op::Load { ptr, .. } = &mut inst.op {
                    *ptr = new_ptr;
                }
            }
        }
        pass.defs.insert(inst.id, inst.clone());
        body.push(inst);
    }
    out.body = body;
    out.params.extend(pass.params);
    out.gathers = pass.gathers;
    out
}

struct Hoist {
    next_id: u32,
    defs: HashMap<ValueId, Inst>,
    ptr_params: HashSet<String>,
    /// Pointers the kernel stores to: looking them up before it runs could read stale data.
    written: HashSet<String>,
    gathers: Vec<Gather>,
    params: Vec<KernelParam>,
}

impl Hoist {
    fn op(&self, id: ValueId) -> Option<&Op> {
        self.defs.get(&id).map(|i| &i.op)
    }

    fn pointer_param(&self, id: ValueId) -> Option<&str> {
        match self.op(id)? {
            Op::Param(name) if self.ptr_params.contains(name) => Some(name),
            _ => None,
        }
    }

    fn push(&mut self, like: &Inst, op: Op, body: &mut Vec<Inst>) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        let inst = Inst {
            id,
            op,
            ..like.clone()
        };
        self.defs.insert(id, inst.clone());
        body.push(inst);
        id
    }

    /// If `ptr` is `table + f(loaded indices)`, return a pointer to the pre-gathered input.
    fn hoist(
        &mut self,
        ptr: ValueId,
        mask: Option<ValueId>,
        load: &Inst,
        body: &mut Vec<Inst>,
    ) -> Option<ValueId> {
        let Op::Add(a, b) = *self.op(ptr)? else {
            return None;
        };
        let (table, index_id) = match (self.pointer_param(a), self.pointer_param(b)) {
            (Some(t), None) => (t.to_string(), b),
            (None, Some(t)) => (t.to_string(), a),
            _ => return None,
        };
        let mut info = IndexExpr::default();
        let index = self.index_expr(index_id, mask, &mut info)?;
        let tile_ptr = info.tile_ptr?;
        if info
            .sources
            .iter()
            .chain([&table])
            .any(|p| self.written.contains(p))
        {
            return None;
        }

        let mut name = format!("{table}_at_{}", self.gathers.len());
        while self.ptr_params.contains(&name) {
            name.push('_');
        }
        self.ptr_params.insert(name.clone());
        self.params.push(KernelParam {
            name: name.clone(),
            kind: ParamKind::Pointer {
                elem_hint: load.ty.dtype()?,
            },
            span: load.span,
        });
        self.gathers.push(Gather {
            name: name.clone(),
            table,
            index,
            sources: info.sources,
            span: load.span,
        });
        self.rebase(tile_ptr, &name, body)
    }

    /// Rebuild `idx_ptr + offsets` as `name + offsets`.
    fn rebase(&mut self, ptr: ValueId, name: &str, body: &mut Vec<Inst>) -> Option<ValueId> {
        let inst = self.defs.get(&ptr)?.clone();
        let op = match inst.op {
            Op::Param(_) => Op::Param(name.to_string()),
            Op::Add(a, b) if self.has_pointer(a) => Op::Add(self.rebase(a, name, body)?, b),
            Op::Add(a, b) => Op::Add(a, self.rebase(b, name, body)?),
            _ => return None,
        };
        Some(self.push(&inst, op, body))
    }

    fn has_pointer(&self, id: ValueId) -> bool {
        self.pointer_param(id).is_some()
            || matches!(self.op(id), Some(Op::Add(a, b)) if self.has_pointer(*a) || self.has_pointer(*b))
    }

    /// Split `param + off1 + off2` into the parameter and its offsets.
    fn split_pointer(&self, id: ValueId, offsets: &mut Vec<ValueId>) -> Option<String> {
        if let Some(name) = self.pointer_param(id) {
            return Some(name.to_string());
        }
        let Op::Add(a, b) = *self.op(id)? else {
            return None;
        };
        let (ptr, off) = if self.has_pointer(a) { (a, b) } else { (b, a) };
        offsets.push(off);
        self.split_pointer(ptr, offsets)
    }

    /// Translate an index computed only from loaded values and scalars into a JAX expression over
    /// whole arrays. Anything position-dependent (`program_id`, `arange`) returns `None`.
    fn index_expr(
        &self,
        id: ValueId,
        gather_mask: Option<ValueId>,
        info: &mut IndexExpr,
    ) -> Option<String> {
        let mut bin = |a: &ValueId, b: &ValueId| {
            Some((
                self.index_expr(*a, gather_mask, info)?,
                self.index_expr(*b, gather_mask, info)?,
            ))
        };
        let infix = |(a, b): (String, String), op: &str| format!("({a} {op} {b})");
        match self.op(id)? {
            Op::Param(name) if !self.ptr_params.contains(name) => Some(name.clone()),
            Op::ConstInt(v) => Some(v.to_string()),
            Op::Add(a, b) => bin(a, b).map(|p| infix(p, "+")),
            Op::Sub(a, b) => bin(a, b).map(|p| infix(p, "-")),
            Op::Mul(a, b) => bin(a, b).map(|p| infix(p, "*")),
            Op::FloorDiv(a, b) => bin(a, b).map(|p| infix(p, "//")),
            Op::Mod(a, b) => bin(a, b).map(|p| infix(p, "%")),
            Op::Maximum(a, b) => bin(a, b).map(|(a, b)| format!("jnp.maximum({a}, {b})")),
            Op::Minimum(a, b) => bin(a, b).map(|(a, b)| format!("jnp.minimum({a}, {b})")),
            Op::Cast { value, to } => {
                let v = self.index_expr(*value, gather_mask, info)?;
                Some(format!("{v}.astype({})", to.jnp_dtype()))
            }
            Op::Load { ptr, mask, .. } => {
                // Masked-off indices only matter if the gather itself ignores the mask.
                if mask.is_some() && *mask != gather_mask {
                    return None;
                }
                let mut offsets = Vec::new();
                let source = self.split_pointer(*ptr, &mut offsets)?;
                match info.tile_ptr {
                    None => info.tile_ptr = Some(*ptr),
                    Some(first) => {
                        let mut first_offsets = Vec::new();
                        self.split_pointer(first, &mut first_offsets)?;
                        if first_offsets != offsets {
                            return None;
                        }
                    }
                }
                if !info.sources.contains(&source) {
                    info.sources.push(source.clone());
                }
                Some(source)
            }
            _ => None,
        }
    }
}

fn collect_written(insts: &[Inst], origins: &HashMap<ValueId, String>, out: &mut HashSet<String>) {
    for inst in insts {
        match &inst.op {
            Op::Store { ptr, .. } | Op::Atomic { ptr, .. } => {
                out.extend(origins.get(ptr).cloned());
            }
            Op::For { body, .. } | Op::While { body, .. } => collect_written(body, origins, out),
            Op::If {
                then_body,
                else_body,
                ..
            } => {
                collect_written(then_body, origins, out);
                collect_written(else_body, origins, out);
            }
            _ => {}
        }
    }
}

fn max_id(insts: &[Inst]) -> u32 {
    let nested = |carries: &[crate::ir::CarryBinding], bodies: &[&[Inst]]| {
        let args = carries.iter().map(|c| c.block_arg.0);
        args.chain(bodies.iter().map(|b| max_id(b))).max()
    };
    insts
        .iter()
        .map(|i| {
            let inner = match &i.op {
                Op::For {
                    iv, carries, body, ..
                } => nested(carries, &[body]).max(Some(iv.0)),
                Op::While {
                    carries,
                    cond_body,
                    body,
                    ..
                } => nested(carries, &[cond_body, body]),
                Op::If {
                    then_body,
                    else_body,
                    ..
                } => nested(&[], &[then_body, else_body]),
                _ => None,
            };
            i.id.0.max(inner.unwrap_or(0))
        })
        .max()
        .unwrap_or(0)
}
