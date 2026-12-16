//! Lower parsed TTIR into `TileIR`.
//!
//! TTIR makes every broadcast explicit (`tt.splat`, `tt.broadcast`). `TileIR` follows NumPy
//! broadcasting instead, so those ops are tracked as *lazy* shapes and only materialized where an
//! op needs the full tile. This keeps the IR close to what the Python frontend produces.

use super::ttir_parser::{is_anonymous, parse_ttir, BlockArg, RawFunc, RawOp, Region, Ty};
use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    AtomicKind, CarryBinding, CmpOp, DType, DimExpr, Inst, IrType, Kernel, KernelParam, Module, Op,
    ParamKind, ValueId,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Const {
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Const {
    fn is_zero(self) -> bool {
        match self {
            Const::Int(v) => v == 0,
            Const::Float(v) => v == 0.0 && v.is_sign_positive(),
            Const::Bool(v) => !v,
        }
    }
}

/// A TTIR SSA value: `actual` is the shape its `TileIR` value really has, which may still need
/// broadcasting to the declared `ty.shape`.
#[derive(Debug, Clone)]
struct Val {
    id: ValueId,
    actual: Vec<usize>,
    ty: Ty,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Reduction {
    Sum,
    Max,
    Min,
}

type LResult<T> = Result<T, Diagnostic>;

/// Lower TTIR text. `arg_names` (if non-empty) replaces the kernel's argument names in order.
pub fn lower_ttir_source(source: &str, arg_names: &[String]) -> LResult<Module> {
    let funcs = parse_ttir(source)?;
    if funcs.is_empty() {
        return Err(Diagnostic::NoTritonKernel {
            span: Span::new(0, source.len().min(1)),
        });
    }
    let kernels = funcs
        .iter()
        .map(|f| lower_func(f, arg_names))
        .collect::<LResult<_>>()?;
    Ok(Module { kernels })
}

fn unsupported(construct: &str, reason: impl Into<String>, span: Span) -> Diagnostic {
    Diagnostic::UnsupportedConstruct {
        construct: construct.into(),
        reason: reason.into(),
        span,
    }
}

fn malformed(op: &RawOp, what: &str) -> Diagnostic {
    Diagnostic::ParseError {
        message: format!("TTIR: `{}` {what}", op.name),
        span: op.span,
    }
}

fn py_ident(name: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if s.starts_with(|c: char| c.is_ascii_digit()) {
        s.insert_str(0, "arg");
    }
    s
}

fn lower_func(func: &RawFunc, arg_names: &[String]) -> LResult<Kernel> {
    if !arg_names.is_empty() && arg_names.len() != func.args.len() {
        return Err(unsupported(
            "--arg-names",
            format!(
                "`@{}` takes {} arguments but {} names were given",
                func.name,
                func.args.len(),
                arg_names.len()
            ),
            func.span,
        ));
    }

    let mut lw = Lowerer::default();
    let mut params: Vec<KernelParam> = Vec::new();
    for (i, arg) in func.args.iter().enumerate() {
        let name = match (arg_names.get(i), &arg.source_name) {
            (Some(n), _) => py_ident(n),
            (None, Some(n)) if is_anonymous(&arg.name) => py_ident(n),
            _ => py_ident(&arg.name),
        };
        if params.iter().any(|p| p.name == name) {
            return Err(unsupported(
                &name,
                "Two kernel arguments share this name; pass distinct --arg-names",
                func.span,
            ));
        }
        if !arg.ty.shape.is_empty() {
            return Err(unsupported(
                "tensor argument",
                "Kernel arguments must be scalars or `!tt.ptr`",
                func.span,
            ));
        }
        let elem = arg.ty.elem;
        let kind = if arg.ty.is_ptr {
            ParamKind::Pointer { elem_hint: elem }
        } else {
            ParamKind::Scalar { dtype: elem }
        };
        let id = lw.emit(ir_type(&arg.ty, &[]), Op::Param(name.clone()), func.span);
        lw.bind(&arg.name, id, &[], &arg.ty);
        params.push(KernelParam {
            name,
            kind,
            span: func.span,
        });
    }
    lw.ops(&func.body)?;

    // Older Triton releases mangle argument types into the symbol: `kernel__Pfp32_i32__12c64`.
    let name = func.name.split("__P").next().unwrap_or(&func.name);
    Ok(Kernel {
        name: py_ident(name),
        params,
        gathers: Vec::new(),
        body: lw.insts,
        span: func.span,
    })
}

fn dims(shape: &[usize]) -> Vec<DimExpr> {
    shape.iter().map(|&d| DimExpr::Const(d)).collect()
}

fn ir_type(ty: &Ty, actual: &[usize]) -> IrType {
    match (actual.is_empty(), ty.is_ptr) {
        (true, true) => IrType::Ptr { elem: ty.elem },
        (true, false) => IrType::Scalar(ty.elem),
        (false, _) => IrType::Tile {
            elem: ty.elem,
            shape: dims(actual),
        },
    }
}

/// Right-aligned NumPy broadcast of already shape-checked operands.
fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
    let rank = a.len().max(b.len());
    let at = |s: &[usize], i: usize| (i + s.len()).checked_sub(rank).map_or(1, |j| s[j]);
    (0..rank).map(|i| at(a, i).max(at(b, i))).collect()
}

/// Position of the unit dimension whose insertion turns `from` into `to`.
fn inserted_unit(from: &[usize], to: &[usize]) -> Option<usize> {
    (0..to.len()).find(|&p| to[p] == 1 && [&to[..p], &to[p + 1..]].concat() == from)
}

fn is_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16 | DType::FP8)
}

fn parse_literal(text: &str, elem: DType) -> Option<Const> {
    let text = text.trim();
    match text {
        "true" => return Some(Const::Bool(true)),
        "false" => return Some(Const::Bool(false)),
        _ => {}
    }
    if !is_float(elem) {
        return text.parse().ok().map(Const::Int);
    }
    // MLIR prints infinities and NaNs as raw bit patterns.
    let value = if let Some(hex) = text.strip_prefix("0x") {
        let bits = u32::from_str_radix(hex, 16).ok()?;
        match elem {
            DType::F32 => f64::from(f32::from_bits(bits)),
            DType::BF16 => f64::from(f32::from_bits(bits << 16)),
            DType::F16 => match bits {
                0x7C00 => f64::INFINITY,
                0xFC00 => f64::NEG_INFINITY,
                b if b & 0x7C00 == 0x7C00 => f64::NAN,
                _ => return None,
            },
            _ => return None,
        }
    } else {
        text.parse().ok()?
    };
    Some(Const::Float(value))
}

#[derive(Default)]
struct Lowerer {
    next_id: u32,
    insts: Vec<Inst>,
    env: HashMap<String, Val>,
    consts: HashMap<ValueId, Const>,
    /// Single-axis reductions, so a following unit `reshape` can become `keep_dims=True`.
    reductions: HashMap<ValueId, (Reduction, Val, usize)>,
}

impl Lowerer {
    fn fresh(&mut self) -> ValueId {
        let id = ValueId(self.next_id);
        self.next_id += 1;
        id
    }

    fn emit(&mut self, ty: IrType, op: Op, span: Span) -> ValueId {
        let id = self.fresh();
        self.insts.push(Inst { id, ty, op, span });
        id
    }

    fn bind(&mut self, name: &str, id: ValueId, actual: &[usize], ty: &Ty) {
        self.env.insert(
            name.to_string(),
            Val {
                id,
                actual: actual.to_vec(),
                ty: ty.clone(),
            },
        );
    }

    fn operand(&self, op: &RawOp, i: usize) -> LResult<Val> {
        let name = op
            .operands
            .get(i)
            .ok_or_else(|| malformed(op, "is missing an operand"))?;
        self.env
            .get(name)
            .cloned()
            .ok_or_else(|| Diagnostic::UndefinedVariable {
                name: format!("%{name}"),
                span: op.span,
            })
    }

    fn operands_from(&self, op: &RawOp, first: usize) -> LResult<Vec<Val>> {
        (first..op.operands.len())
            .map(|i| self.operand(op, i))
            .collect()
    }

    fn emit_const(&mut self, c: Const, elem: DType, span: Span) -> ValueId {
        let op = match c {
            Const::Int(v) => Op::ConstInt(v),
            Const::Float(v) => Op::ConstFloat(v),
            Const::Bool(v) => Op::ConstBool(v),
        };
        let id = self.emit(IrType::Scalar(elem), op, span);
        self.consts.insert(id, c);
        id
    }

    /// Return a value whose `TileIR` shape equals its declared TTIR shape. Pointers are only ever
    /// consumed symbolically, so they stay lazy.
    fn full(&mut self, v: &Val, span: Span) -> ValueId {
        if v.actual == v.ty.shape || v.ty.is_ptr {
            return v.id;
        }
        let shape = dims(&v.ty.shape);
        let dtype = v.ty.elem;
        let op = match self.consts.get(&v.id) {
            Some(c) if c.is_zero() => Op::Zeros { shape, dtype },
            Some(_) => Op::Full {
                shape,
                value: v.id,
                dtype,
            },
            None => Op::BroadcastTo { value: v.id, shape },
        };
        self.emit(ir_type(&v.ty, &v.ty.shape), op, span)
    }

    fn full_val(&mut self, v: &Val, span: Span) -> Val {
        Val {
            id: self.full(v, span),
            actual: v.ty.shape.clone(),
            ty: v.ty.clone(),
        }
    }

    fn result_ty(&self, op: &RawOp) -> LResult<Ty> {
        op.result_types
            .first()
            .or(op.operand_types.last())
            .cloned()
            .ok_or_else(|| malformed(op, "has no type signature"))
    }

    fn set(&mut self, op: &RawOp, id: ValueId, actual: &[usize], ty: &Ty) -> LResult<()> {
        let name = op
            .results
            .first()
            .ok_or_else(|| malformed(op, "has no result name"))?;
        self.bind(name, id, actual, ty);
        Ok(())
    }

    /// Emit `ir` as a value that already has the full declared shape, and bind it to the result.
    fn define(&mut self, op: &RawOp, ty: &Ty, ir: Op) -> LResult<()> {
        let id = self.emit(ir_type(ty, &ty.shape), ir, op.span);
        self.set(op, id, &ty.shape, ty)
    }

    /// Emit an op that follows NumPy broadcasting over all of `args`.
    fn elementwise(&mut self, op: &RawOp, args: &[&Val], ty: &Ty, ir: Op) -> LResult<()> {
        let actual = args
            .iter()
            .fold(Vec::new(), |acc, v| broadcast(&acc, &v.actual));
        let id = self.emit(ir_type(ty, &actual), ir, op.span);
        self.set(op, id, &actual, ty)
    }

    fn unary(&mut self, op: &RawOp, f: fn(ValueId) -> Op) -> LResult<()> {
        let x = self.operand(op, 0)?;
        self.elementwise(op, &[&x], &x.ty, f(x.id))
    }

    fn binary(&mut self, op: &RawOp, f: fn(ValueId, ValueId) -> Op) -> LResult<()> {
        let (a, b) = (self.operand(op, 0)?, self.operand(op, 1)?);
        self.elementwise(op, &[&a, &b], &a.ty, f(a.id, b.id))
    }

    fn cast(&mut self, op: &RawOp) -> LResult<()> {
        let x = self.operand(op, 0)?;
        let ty = self.result_ty(op)?;
        if let Some(&c) = self.consts.get(&x.id) {
            let folded = match c {
                Const::Int(v) if is_float(ty.elem) => Const::Float(v as f64),
                Const::Bool(v) if is_float(ty.elem) => Const::Float(f64::from(u8::from(v))),
                Const::Bool(v) => Const::Int(i64::from(v)),
                Const::Float(v) if !is_float(ty.elem) => Const::Int(v as i64),
                other => other,
            };
            let id = self.emit_const(folded, ty.elem, op.span);
            return self.set(op, id, &x.actual, &ty);
        }
        let ir = Op::Cast {
            value: x.id,
            to: ty.elem,
        };
        self.elementwise(op, &[&x], &ty, ir)
    }

    /// Rebind the operand under the result type without emitting anything.
    fn alias(&mut self, op: &RawOp) -> LResult<()> {
        let x = self.operand(op, 0)?;
        let ty = self.result_ty(op)?;
        self.set(op, x.id, &x.actual, &ty)
    }

    fn cmp(&mut self, op: &RawOp) -> LResult<()> {
        let pred = op.words.first().map_or("", String::as_str);
        let kind = match pred {
            "eq" | "oeq" => CmpOp::Eq,
            "ne" | "une" => CmpOp::Ne,
            "slt" | "olt" => CmpOp::Lt,
            "sle" | "ole" => CmpOp::Le,
            "sgt" | "ogt" => CmpOp::Gt,
            "sge" | "oge" => CmpOp::Ge,
            _ => {
                return Err(unsupported(
                    &format!("{} {pred}", op.name),
                    "Comparison predicate has no exact JAX equivalent operator",
                    op.span,
                ))
            }
        };
        let (lhs, rhs) = (self.operand(op, 0)?, self.operand(op, 1)?);
        let ty = Ty {
            elem: DType::Bool,
            ..lhs.ty.clone()
        };
        let ir = Op::Cmp {
            op: kind,
            lhs: lhs.id,
            rhs: rhs.id,
        };
        self.elementwise(op, &[&lhs, &rhs], &ty, ir)
    }

    fn constant(&mut self, op: &RawOp) -> LResult<()> {
        let text = op.words.join(" ");
        let ty = op.operand_types.first().cloned().unwrap_or(Ty {
            shape: Vec::new(),
            elem: DType::Bool, // `arith.constant true` omits its type
            is_ptr: false,
        });
        let literal = text
            .strip_prefix("dense<")
            .and_then(|t| t.strip_suffix('>'))
            .unwrap_or(&text);
        let c = parse_literal(literal, ty.elem).ok_or_else(|| {
            unsupported(
                "arith.constant",
                format!("Only scalar and splat constants are supported, got `{text}`"),
                op.span,
            )
        })?;
        let id = self.emit_const(c, ty.elem, op.span);
        self.set(op, id, &[], &ty)
    }

    /// `tt.expand_dims` and `tt.reshape`.
    fn reshape(&mut self, op: &RawOp) -> LResult<()> {
        let x = self.operand(op, 0)?;
        let ty = self.result_ty(op)?;
        if x.actual.is_empty() && !x.ty.shape.is_empty() {
            return self.set(op, x.id, &[], &ty); // reshaping a splat
        }
        let x = self.full_val(&x, op.span);
        if let Some((kind, input, axis)) = self.reductions.get(&x.id).cloned() {
            let mut kept = input.ty.shape.clone();
            kept[axis] = 1;
            if kept == ty.shape {
                return self.define(op, &ty, reduction_op(kind, input.id, axis, true));
            }
        }
        let axis = match op.attrs.contains_key("axis") {
            true => Some(self.attr_usize(op, "axis")?),
            false => inserted_unit(&x.ty.shape, &ty.shape),
        };
        let ir = match axis {
            Some(axis) => Op::ExpandDims { value: x.id, axis },
            None => Op::Reshape {
                value: x.id,
                shape: dims(&ty.shape),
            },
        };
        self.define(op, &ty, ir)
    }

    fn attr_int(&self, op: &RawOp, key: &str) -> LResult<i64> {
        op.attrs
            .get(key)
            .and_then(|v| v.split(':').next()?.trim().parse().ok())
            .ok_or_else(|| malformed(op, &format!("needs an integer `{key}` attribute")))
    }

    fn attr_usize(&self, op: &RawOp, key: &str) -> LResult<usize> {
        usize::try_from(self.attr_int(op, key)?)
            .map_err(|_| malformed(op, &format!("needs a non-negative `{key}`")))
    }

    /// Recognize a combiner region that applies one known op to its two arguments.
    fn combiner(&self, op: &RawOp) -> LResult<Reduction> {
        let reject = || {
            unsupported(
                &op.name,
                "Only single-operand sum/max/min combiners lower to JAX reductions (argmax/argmin and custom combiners do not)",
                op.span,
            )
        };
        let [Region { args, ops }] = op.regions.as_slice() else {
            return Err(reject());
        };
        let ([a, b], [body, ret]) = (args.as_slice(), ops.as_slice()) else {
            return Err(reject());
        };
        let direct = body.operands == [a.name.as_str(), b.name.as_str()]
            || body.operands == [b.name.as_str(), a.name.as_str()];
        if op.operands.len() != 1 || !direct || ret.operands != body.results {
            return Err(reject());
        }
        match body.name.as_str() {
            "arith.addf" | "arith.addi" => Ok(Reduction::Sum),
            "arith.maximumf" | "arith.maxnumf" | "arith.maxsi" => Ok(Reduction::Max),
            "arith.minimumf" | "arith.minnumf" | "arith.minsi" => Ok(Reduction::Min),
            _ => Err(reject()),
        }
    }

    fn reduce(&mut self, op: &RawOp) -> LResult<()> {
        let kind = self.combiner(op)?;
        let axis = self.attr_usize(op, "axis")?;
        let x = self.operand(op, 0)?;
        let input = self.full_val(&x, op.span);
        if axis >= input.ty.shape.len() {
            return Err(malformed(op, "has an out-of-range `axis`"));
        }
        let ty = self.result_ty(op)?;
        if op.name == "tt.scan" {
            if kind != Reduction::Sum || op.attrs.get("reverse").is_some_and(|r| r == "true") {
                return Err(unsupported(
                    "tt.scan",
                    "Only a forward cumulative sum is supported",
                    op.span,
                ));
            }
            let ir = Op::CumSum {
                value: input.id,
                axis,
            };
            return self.define(op, &ty, ir);
        }
        let ir = reduction_op(kind, input.id, axis, false);
        let id = self.emit(ir_type(&ty, &ty.shape), ir, op.span);
        self.reductions.insert(id, (kind, input, axis));
        self.set(op, id, &ty.shape, &ty)
    }

    fn dot(&mut self, op: &RawOp) -> LResult<()> {
        let args = self.operands_from(op, 0)?;
        let [a, b, c] = args.as_slice() else {
            return Err(malformed(op, "needs three operands"));
        };
        let ty = self.result_ty(op)?;
        if ty.shape.len() != 2 {
            return Err(unsupported(
                "tt.dot",
                "Only 2D tile matmuls are supported",
                op.span,
            ));
        }
        let lhs = self.full(a, op.span);
        let rhs = self.full(b, op.span);
        let acc = match self.consts.get(&c.id) {
            Some(k) if k.is_zero() => None,
            _ => Some(self.full(c, op.span)),
        };
        self.define(op, &ty, Op::Dot { lhs, rhs, acc })
    }

    fn trans(&mut self, op: &RawOp) -> LResult<()> {
        let x = self.operand(op, 0)?;
        let ty = self.result_ty(op)?;
        let order: Option<Vec<usize>> = op.attrs.get("order").and_then(|o| {
            let list = o.strip_prefix("array<")?.strip_suffix('>')?;
            let (_, list) = list.split_once(':')?;
            list.split(',').map(|d| d.trim().parse().ok()).collect()
        });
        let perm = order
            .filter(|p| p.len() == ty.shape.len())
            .ok_or_else(|| malformed(op, "needs an `order` permutation"))?;
        let value = self.full(&x, op.span);
        let ir = if perm == [1, 0] {
            Op::Trans { value }
        } else {
            Op::Permute { value, dims: perm }
        };
        self.define(op, &ty, ir)
    }

    fn join(&mut self, op: &RawOp) -> LResult<()> {
        let (a, b) = (self.operand(op, 0)?, self.operand(op, 1)?);
        let (lhs, rhs) = (self.full(&a, op.span), self.full(&b, op.span));
        let ty = self.result_ty(op)?;
        self.define(op, &ty, Op::Join { lhs, rhs })
    }

    fn split(&mut self, op: &RawOp) -> LResult<()> {
        if op.results.len() != 2 {
            return Err(malformed(op, "must have two results"));
        }
        let x = self.operand(op, 0)?;
        let half = self.result_ty(op)?;
        let half_ir = ir_type(&half, &half.shape);
        let value = self.full(&x, op.span);
        let source = self.emit(
            IrType::Tuple(vec![half_ir.clone(), half_ir.clone()]),
            Op::Split { value },
            op.span,
        );
        for (index, name) in op.results.iter().enumerate() {
            let ir = Op::ExtractTuple { source, index };
            let id = self.emit(half_ir.clone(), ir, op.span);
            self.bind(name, id, &half.shape, &half);
        }
        Ok(())
    }

    fn pointer(&self, op: &RawOp) -> LResult<Val> {
        let p = self.operand(op, 0)?;
        if p.actual != p.ty.shape {
            return Err(unsupported(
                &op.name,
                "Elements along a broadcast dimension address the same location; no BlockSpec describes that access",
                op.span,
            ));
        }
        Ok(p)
    }

    fn optional_mask(&self, op: &RawOp, i: usize) -> LResult<Option<ValueId>> {
        if op.operands.len() <= i {
            return Ok(None);
        }
        let m = self.operand(op, i)?;
        Ok((self.consts.get(&m.id) != Some(&Const::Bool(true))).then_some(m.id))
    }

    fn load(&mut self, op: &RawOp) -> LResult<()> {
        let ptr = self.pointer(op)?;
        let mask = self.optional_mask(op, 1)?;
        let other = match op.operands.len() {
            3 if mask.is_some() => Some(self.operand(op, 2)?.id),
            _ => None,
        };
        let ty = Ty {
            is_ptr: false,
            ..ptr.ty.clone()
        };
        let ir = Op::Load {
            ptr: ptr.id,
            mask,
            other,
        };
        self.define(op, &ty, ir)
    }

    fn store(&mut self, op: &RawOp) -> LResult<()> {
        let ptr = self.pointer(op)?;
        let v = self.operand(op, 1)?;
        let value = self.full(&v, op.span);
        let mask = self.optional_mask(op, 2)?;
        let ir = Op::Store {
            ptr: ptr.id,
            value,
            mask,
        };
        self.emit(IrType::Void, ir, op.span);
        Ok(())
    }

    fn atomic(&mut self, op: &RawOp) -> LResult<()> {
        let word = op.words.first().map_or("", String::as_str);
        let kind = match word {
            "add" | "fadd" => AtomicKind::Add,
            "max" => AtomicKind::Max,
            "min" => AtomicKind::Min,
            "xchg" => AtomicKind::Xchg,
            "and" => AtomicKind::And,
            "or" => AtomicKind::Or,
            _ => {
                return Err(unsupported(
                    &format!("tt.atomic_rmw {word}"),
                    "Atomic kind has no Tier 3 lowering",
                    op.span,
                ))
            }
        };
        let ptr = self.pointer(op)?;
        let v = self.operand(op, 1)?;
        let value = self.full(&v, op.span);
        let mask = self.optional_mask(op, 2)?;
        let ir = Op::Atomic {
            kind,
            ptr: ptr.id,
            value,
            mask,
        };
        self.define(op, &v.ty, ir)
    }

    /// Lower `region` into its own instruction list; returns it with the terminator's operands.
    fn region(&mut self, region: &Region, terminator: &str) -> LResult<(Vec<Inst>, Vec<Val>)> {
        let outer = std::mem::take(&mut self.insts);
        let mut yields = Vec::new();
        for op in &region.ops {
            if op.name == terminator {
                for v in self.operands_from(op, 0)? {
                    yields.push(self.full_val(&v, op.span));
                }
            } else {
                self.op(op)?;
            }
        }
        Ok((std::mem::replace(&mut self.insts, outer), yields))
    }

    fn carries(&mut self, inits: &[Val], args: &[BlockArg], span: Span) -> Vec<CarryBinding> {
        inits
            .iter()
            .zip(args)
            .map(|(init, arg)| {
                let init = self.full(init, span);
                let block_arg = self.fresh();
                self.bind(&arg.name, block_arg, &arg.ty.shape, &arg.ty);
                CarryBinding {
                    name: py_ident(&arg.name),
                    init,
                    block_arg,
                }
            })
            .collect()
    }

    fn extract_results(&mut self, op: &RawOp, source: ValueId) -> LResult<()> {
        for (index, (name, ty)) in op.results.iter().zip(&op.result_types).enumerate() {
            let ir = Op::ExtractCarry { source, index };
            let id = self.emit(ir_type(ty, &ty.shape), ir, op.span);
            self.bind(name, id, &ty.shape, ty);
        }
        Ok(())
    }

    fn check_yield(&self, op: &RawOp, got: usize) -> LResult<()> {
        if got == op.result_types.len() && got == op.results.len() {
            Ok(())
        } else {
            Err(malformed(op, "region yields the wrong number of values"))
        }
    }

    fn scf_for(&mut self, op: &RawOp) -> LResult<()> {
        let (start, end, step) = (
            self.operand(op, 0)?.id,
            self.operand(op, 1)?.id,
            self.operand(op, 2)?.id,
        );
        let inits = self.operands_from(op, 3)?;
        let region = &op.regions[0];
        let iv = self.fresh();
        self.bind(&region.args[0].name, iv, &[], &region.args[0].ty);
        let carries = self.carries(&inits, &region.args[1..], op.span);
        let (body, yields) = self.region(region, "scf.yield")?;
        self.check_yield(op, yields.len())?;
        let ir = Op::For {
            iv,
            iv_name: py_ident(&region.args[0].name),
            start,
            end,
            step,
            carries,
            body,
            yielded: yields.iter().map(|v| v.id).collect(),
        };
        let id = self.emit(IrType::Void, ir, op.span);
        self.extract_results(op, id)
    }

    fn scf_if(&mut self, op: &RawOp) -> LResult<()> {
        let cond = self.operand(op, 0)?.id;
        let (then_body, then_yield) = self.region(&op.regions[0], "scf.yield")?;
        let (else_body, else_yield) = self.region(&op.regions[1], "scf.yield")?;
        self.check_yield(op, then_yield.len())?;
        self.check_yield(op, else_yield.len())?;
        let ids = |vals: &[Val]| vals.iter().map(|v| v.id).collect();
        let ir = Op::If {
            cond,
            carry_names: op.results.iter().map(|r| py_ident(r)).collect(),
            then_yield: ids(&then_yield),
            else_yield: ids(&else_yield),
            then_body,
            else_body,
        };
        let id = self.emit(IrType::Void, ir, op.span);
        self.extract_results(op, id)
    }

    fn scf_while(&mut self, op: &RawOp) -> LResult<()> {
        let inits = self.operands_from(op, 0)?;
        let (before, after) = (&op.regions[0], &op.regions[1]);
        let carries = self.carries(&inits, &before.args, op.span);
        let (cond_body, forwarded) = self.region(before, "scf.condition")?;
        // `TileIR` while-loops carry one value set through both regions.
        let same_set = forwarded.len() == carries.len() + 1
            && forwarded[1..]
                .iter()
                .zip(&carries)
                .all(|(v, c)| v.id == c.block_arg)
            && after.args.len() == carries.len();
        if !same_set {
            return Err(unsupported(
                "scf.while",
                "`scf.condition` must forward exactly the loop-carried values, in order",
                op.span,
            ));
        }
        for (arg, c) in after.args.iter().zip(&carries) {
            self.bind(&arg.name, c.block_arg, &arg.ty.shape, &arg.ty);
        }
        let (body, yields) = self.region(after, "scf.yield")?;
        self.check_yield(op, yields.len())?;
        let ir = Op::While {
            carries,
            cond_body,
            cond_val: forwarded[0].id,
            body,
            yielded: yields.iter().map(|v| v.id).collect(),
        };
        let id = self.emit(IrType::Void, ir, op.span);
        self.extract_results(op, id)
    }

    /// `xori %x, true` is how MLIR spells logical not.
    fn logical_not(&mut self, op: &RawOp) -> LResult<()> {
        let (a, b) = (self.operand(op, 0)?, self.operand(op, 1)?);
        let is_true = |v: &Val| self.consts.get(&v.id) == Some(&Const::Bool(true));
        let x = if is_true(&b) {
            a
        } else if is_true(&a) {
            b
        } else {
            return Err(unsupported(
                "arith.xori",
                "Only logical not (`xori %x, true`) is supported",
                op.span,
            ));
        };
        self.elementwise(op, &[&x], &x.ty, Op::Not(x.id))
    }

    /// Vendor math-library calls (`libdevice.tanh` becomes symbol `__nv_tanhf`).
    fn extern_call(&mut self, op: &RawOp) -> LResult<()> {
        let symbol = op.attrs.get("symbol").map_or("", |s| s.trim_matches('"'));
        let name = symbol
            .strip_prefix("__nv_")
            .and_then(|s| s.strip_suffix('f'))
            .or_else(|| symbol.strip_prefix("__ocml_")?.strip_suffix("_f32"));
        let f: fn(ValueId) -> Op = match name {
            Some("tanh") => Op::Tanh,
            Some("fabs") => Op::Abs,
            Some("exp") => Op::Exp,
            Some("exp2") => Op::Exp2,
            Some("log") => Op::Log,
            Some("log2") => Op::Log2,
            Some("sqrt") => Op::Sqrt,
            Some("rsqrt") => Op::Rsqrt,
            Some("cos") => Op::Cos,
            Some("sin") => Op::Sin,
            Some("floor") => Op::Floor,
            Some("ceil") => Op::Ceil,
            _ => {
                return Err(unsupported(
                    &format!("tt.extern_elementwise {symbol}"),
                    "External device-library function has no TileIR equivalent",
                    op.span,
                ))
            }
        };
        self.unary(op, f)
    }

    fn select(&mut self, op: &RawOp) -> LResult<()> {
        let args = self.operands_from(op, 0)?;
        let [c, x, y] = args.as_slice() else {
            return Err(malformed(op, "needs three operands"));
        };
        if x.ty.is_ptr {
            return Err(unsupported(
                "arith.select",
                "Selecting between pointers is data-dependent addressing",
                op.span,
            ));
        }
        let ir = Op::Where {
            cond: c.id,
            x: x.id,
            y: y.id,
        };
        self.elementwise(op, &[c, x, y], &x.ty, ir)
    }

    fn ops(&mut self, ops: &[RawOp]) -> LResult<()> {
        ops.iter().try_for_each(|op| self.op(op))
    }

    fn op(&mut self, op: &RawOp) -> LResult<()> {
        match op.name.as_str() {
            "arith.constant" => self.constant(op),
            "tt.get_program_id" => {
                let axis = match op.words.first().map(String::as_str) {
                    Some("x" | "0") => 0,
                    Some("y" | "1") => 1,
                    Some("z" | "2") => 2,
                    _ => return Err(malformed(op, "needs an x, y or z axis")),
                };
                let ty = self.result_ty(op)?;
                self.define(op, &ty, Op::ProgramId { axis })
            }
            "tt.make_range" => {
                let start = self.attr_int(op, "start")?;
                let end = DimExpr::Const(self.attr_usize(op, "end")?);
                let ty = self.result_ty(op)?;
                self.define(op, &ty, Op::Arange { start, end })
            }

            // Shape-only and index-width ops change the declared type, not the value.
            "tt.splat" | "tt.broadcast" | "tt.annotate" | "arith.index_cast" => self.alias(op),
            "arith.extsi" if self.operand(op, 0)?.ty.elem != DType::Bool => self.alias(op),
            "arith.bitcast" | "tt.bitcast" if self.operand(op, 0)?.ty == self.result_ty(op)? => {
                self.alias(op)
            }
            "tt.expand_dims" | "tt.reshape" => self.reshape(op),
            "tt.trans" => self.trans(op),
            "tt.split" => self.split(op),
            "tt.join" => self.join(op),

            "tt.addptr" => self.binary(op, Op::Add),
            "tt.load" => self.load(op),
            "tt.store" => self.store(op),
            "tt.atomic_rmw" => self.atomic(op),

            "arith.addi" | "arith.addf" => self.binary(op, Op::Add),
            "arith.subi" | "arith.subf" => self.binary(op, Op::Sub),
            "arith.muli" | "arith.mulf" => self.binary(op, Op::Mul),
            "arith.divf" | "tt.precise_divf" | "tt.approx_divf" => self.binary(op, Op::Div),
            "arith.divsi" | "arith.floordivsi" => self.binary(op, Op::FloorDiv),
            "arith.remsi" => self.binary(op, Op::Mod),
            "arith.andi" => self.binary(op, Op::BitAnd),
            "arith.ori" => self.binary(op, Op::BitOr),
            "arith.xori" => self.logical_not(op),
            "arith.maximumf" | "arith.maxnumf" | "arith.maxsi" => self.binary(op, Op::Maximum),
            "arith.minimumf" | "arith.minnumf" | "arith.minsi" => self.binary(op, Op::Minimum),
            "arith.cmpi" | "arith.cmpf" => self.cmp(op),
            "arith.select" => self.select(op),
            "arith.extf" | "arith.truncf" | "arith.sitofp" | "arith.fptosi" | "arith.trunci"
            | "tt.fp_to_fp" => self.cast(op),
            // Zero-extension only equals a numeric cast for booleans.
            "arith.extui" | "arith.uitofp" if self.operand(op, 0)?.ty.elem == DType::Bool => {
                self.cast(op)
            }

            "arith.negf" => self.unary(op, Op::Neg),
            "math.absf" | "math.absi" => self.unary(op, Op::Abs),
            "math.exp" => self.unary(op, Op::Exp),
            "math.exp2" => self.unary(op, Op::Exp2),
            "math.log" => self.unary(op, Op::Log),
            "math.log2" => self.unary(op, Op::Log2),
            "math.rsqrt" => self.unary(op, Op::Rsqrt),
            "math.sqrt" | "tt.precise_sqrt" => self.unary(op, Op::Sqrt),
            "math.tanh" => self.unary(op, Op::Tanh),
            "math.cos" => self.unary(op, Op::Cos),
            "math.sin" => self.unary(op, Op::Sin),
            "math.floor" => self.unary(op, Op::Floor),
            "math.ceil" => self.unary(op, Op::Ceil),

            "tt.reduce" | "tt.scan" => self.reduce(op),
            "tt.dot" => self.dot(op),
            "scf.for" => self.scf_for(op),
            "scf.if" => self.scf_if(op),
            "scf.while" => self.scf_while(op),

            "tt.return" if op.operands.is_empty() => Ok(()),
            // Debugging aids with no effect on the kernel's results.
            "tt.print" | "tt.assert" => Ok(()),

            "tt.extern_elementwise" => self.extern_call(op),
            "tt.elementwise_inline_asm" => Err(unsupported(
                "tt.elementwise_inline_asm",
                "Raw NVIDIA PTX inline assembly cannot be lowered to TPU Mosaic or JAX/XLA",
                op.span,
            )),
            "tt.call" => Err(unsupported(
                "tt.call",
                "Device-function calls must be inlined first; dump TTIR after Triton's `inline` pass",
                op.span,
            )),
            other => Err(unsupported(
                other,
                "TTIR operation is not lowered to TileIR",
                op.span,
            )),
        }
    }
}

fn reduction_op(kind: Reduction, value: ValueId, axis: usize, keep_dims: bool) -> Op {
    let axis = Some(axis);
    match kind {
        Reduction::Sum => Op::Sum {
            value,
            axis,
            keep_dims,
        },
        Reduction::Max => Op::Max {
            value,
            axis,
            keep_dims,
        },
        Reduction::Min => Op::Min {
            value,
            axis,
            keep_dims,
        },
    }
}
