use crate::codegen::pallas::trace_pointer_origins;
use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    AffineAtom, AffineCoeff, AffineExpr, CmpOp, DimExpr, Inst, Kernel, LoweringTier, Op, ParamKind,
    ValueId,
};
use crate::passes::tiling::Tiling;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Whether a recovered `BlockSpec` corresponds to an input or output `Ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefRole {
    Input,
    Output,
    InOut,
}

/// TPU memory space assigned to a kernel parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySpace {
    /// Static DMA tile prefetched into on-chip VMEM (`BlockSpec`).
    Vmem,
    /// Direct HBM reference used for Tier 2 dynamic slicing / indirect gathers.
    Hbm,
}

/// A synthesized Pallas `BlockSpec(block_shape, index_map)` for a kernel pointer parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub param_name: String,
    pub role: RefRole,
    pub memory_space: MemorySpace,
    pub block_shape: Vec<DimExpr>,
    /// Index-map expressions per tile dimension, e.g. `["pid_0"]`, `["pid_0", "0"]`, or `["pid_0", "pid_2"]`.
    pub index_map_exprs: Vec<String>,
    /// Grid axes referenced by this pointer's `index_map`.
    pub grid_axes: Vec<u8>,
    /// Tensor dimensions indexed by a loop induction variable (for Tier 2 `pl.ds(iv, block_dim)` slicing).
    pub dynamic_loop_axes: Vec<usize>,
    pub span: Span,
}

impl BlockSpec {
    /// Pallas only allows loads from on-chip memory, so loop-sliced HBM inputs are copied into a
    /// VMEM scratch buffer one block at a time.
    pub fn needs_vmem_copy(&self) -> bool {
        self.memory_space == MemorySpace::Hbm
            && self.role == RefRole::Input
            && !self.dynamic_loop_axes.is_empty()
    }

    /// One row per program: `(1, BLOCK_N)` indexed by `pid_0`.
    pub(crate) fn is_unit_row(&self) -> bool {
        self.memory_space == MemorySpace::Vmem
            && self.block_shape.len() == 2
            && matches!(self.block_shape[0], DimExpr::Const(1))
            && self.index_map_exprs.first().is_some_and(|e| e == "pid_0")
    }
}

/// Recorded reason a kernel lowered to Tier 2 or Tier 3 instead of Tier 1 Native Mosaic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierReason {
    pub tier: LoweringTier,
    pub construct: String,
    pub reason: String,
    pub span: Span,
}

/// Full result of the affine & SCEV pointer recovery pass for a single kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineRecoveryResult {
    pub specs: Vec<BlockSpec>,
    pub grid_rank: usize,
    pub reduction_axis: Option<u8>,
    pub has_loop_carried_compute: bool,
    /// TPU-sized tiles chosen by `passes::tiling`. `specs` keeps the kernel's original tiles.
    pub tiling: Option<Tiling>,
    pub tier_reasons: Vec<TierReason>,
}

/// Symbolic value tracked during pointer-expression and SCEV loop analysis.
#[derive(Debug, Clone, PartialEq)]
enum SymVal {
    /// A known device pointer parameter plus an affine offset.
    Ptr { base: String, offset: AffineExpr },
    /// A structured `tl.make_block_ptr` / `tl.advance` handle.
    BlockPtr {
        base: String,
        block_shape: Vec<DimExpr>,
        offsets: Vec<AffineExpr>,
    },
    /// A pure affine integer/index expression.
    Affine(AffineExpr),
    /// A non-affine value (e.g., result of `tl.load`, `pid * pid`, float math).
    NonAffine {
        base_hint: Option<String>,
        reason: String,
    },
}

impl AffineExpr {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
            const_offset: 0,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty() && self.const_offset == 0
    }

    pub fn constant(c: i64) -> Self {
        Self {
            terms: BTreeMap::new(),
            const_offset: c,
        }
    }

    pub fn atom(atom: AffineAtom) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(atom, AffineCoeff::Const(1));
        Self {
            terms,
            const_offset: 0,
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        for (atom, coeff) in &other.terms {
            match terms.get_mut(atom) {
                Some(existing) => {
                    *existing = add_coeffs(existing, coeff);
                }
                None => {
                    terms.insert(atom.clone(), coeff.clone());
                }
            }
        }
        terms.retain(|_, c| !matches!(c, AffineCoeff::Const(0)));
        Self {
            terms,
            const_offset: self.const_offset + other.const_offset,
        }
    }

    pub fn negate(&self) -> Self {
        let mut terms = BTreeMap::new();
        for (atom, coeff) in &self.terms {
            let neg = match coeff {
                AffineCoeff::Const(c) => AffineCoeff::Const(-c),
                AffineCoeff::Symbolic(syms) => {
                    let mut s = vec!["-1".to_string()];
                    s.extend(syms.iter().cloned());
                    AffineCoeff::Symbolic(s)
                }
            };
            terms.insert(atom.clone(), neg);
        }
        Self {
            terms,
            const_offset: -self.const_offset,
        }
    }

    pub fn mul(&self, other: &Self) -> Option<Self> {
        if other.terms.is_empty() {
            let k = other.const_offset;
            if k == 0 {
                return Some(Self::zero());
            }
            let mut terms = BTreeMap::new();
            for (atom, coeff) in &self.terms {
                terms.insert(atom.clone(), scale_coeff_int(coeff, k));
            }
            return Some(Self {
                terms,
                const_offset: self.const_offset * k,
            });
        }

        if self.terms.is_empty() {
            return other.mul(self);
        }

        if let Some(sym_name) = other.as_single_symbol() {
            let mut terms = BTreeMap::new();
            for (atom, coeff) in &self.terms {
                terms.insert(atom.clone(), scale_coeff_sym(coeff, sym_name));
            }
            if self.const_offset != 0 {
                terms.insert(
                    AffineAtom::Symbol(sym_name.to_string()),
                    AffineCoeff::Const(self.const_offset),
                );
            }
            return Some(Self {
                terms,
                const_offset: 0,
            });
        }

        if self.as_single_symbol().is_some() {
            return other.mul(self);
        }

        None
    }

    fn as_single_symbol(&self) -> Option<&str> {
        if self.const_offset != 0 || self.terms.len() != 1 {
            return None;
        }
        let (atom, coeff) = self.terms.iter().next()?;
        if let (AffineAtom::Symbol(name), AffineCoeff::Const(1)) = (atom, coeff) {
            Some(name.as_str())
        } else {
            None
        }
    }
}

fn add_coeffs(a: &AffineCoeff, b: &AffineCoeff) -> AffineCoeff {
    match (a, b) {
        (AffineCoeff::Const(x), AffineCoeff::Const(y)) => AffineCoeff::Const(x + y),
        (AffineCoeff::Symbolic(sa), AffineCoeff::Symbolic(sb)) => {
            let mut merged = sa.clone();
            merged.push("+".into());
            merged.extend(sb.iter().cloned());
            AffineCoeff::Symbolic(merged)
        }
        (AffineCoeff::Symbolic(s), AffineCoeff::Const(c))
        | (AffineCoeff::Const(c), AffineCoeff::Symbolic(s)) => {
            let mut merged = s.clone();
            if *c != 0 {
                merged.push(format!("+{c}"));
            }
            AffineCoeff::Symbolic(merged)
        }
    }
}

fn scale_coeff_int(coeff: &AffineCoeff, k: i64) -> AffineCoeff {
    match coeff {
        AffineCoeff::Const(c) => AffineCoeff::Const(c * k),
        AffineCoeff::Symbolic(syms) => {
            let mut out = vec![k.to_string()];
            out.extend(syms.iter().cloned());
            AffineCoeff::Symbolic(out)
        }
    }
}

fn scale_coeff_sym(coeff: &AffineCoeff, sym: &str) -> AffineCoeff {
    match coeff {
        AffineCoeff::Const(1) => AffineCoeff::Symbolic(vec![sym.to_string()]),
        AffineCoeff::Const(c) => AffineCoeff::Symbolic(vec![c.to_string(), sym.to_string()]),
        AffineCoeff::Symbolic(syms) => {
            let mut out = syms.clone();
            out.push(sym.to_string());
            AffineCoeff::Symbolic(out)
        }
    }
}

struct RecoveryCtx<'a> {
    ptr_params: HashSet<&'a str>,
    /// `tl.constexpr` values, for comparing strides written as names and as literals.
    consts: HashMap<String, i64>,
    /// Induction variables of the enclosing loops, innermost last.
    loops: Vec<ValueId>,
    env: HashMap<ValueId, SymVal>,
    region_results: HashMap<ValueId, Vec<SymVal>>,
    specs: BTreeMap<String, BlockSpec>,
    max_grid_axis: Option<u8>,
    lift_k_loop: bool,
    has_loop_carried_compute: bool,
    tier_reasons: Vec<TierReason>,
}

/// Run affine + SCEV pointer recovery. Data-dependent addresses are an error; run
/// `gather_hoist::hoist_gathers` first to move supported indirect gathers out of the kernel.
pub fn recover_block_specs(kernel: &Kernel) -> Result<AffineRecoveryResult, Diagnostic> {
    let ptr_params: HashSet<&str> = kernel
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Pointer { .. }))
        .map(|p| p.name.as_str())
        .collect();

    let mut ctx = RecoveryCtx {
        ptr_params,
        consts: kernel
            .params
            .iter()
            .filter_map(|p| match p.kind {
                ParamKind::Constexpr { default } => Some((p.name.clone(), default.unwrap_or(128))),
                _ => None,
            })
            .collect(),
        loops: Vec::new(),
        env: HashMap::new(),
        region_results: HashMap::new(),
        specs: BTreeMap::new(),
        max_grid_axis: None,
        lift_k_loop: false,
        has_loop_carried_compute: false,
        tier_reasons: kernel
            .gathers
            .iter()
            .map(|g| TierReason {
                tier: LoweringTier::Tier2DynamicPallas,
                construct: format!("indirect gather on `{}`", g.table),
                reason: "The lookup runs in JAX before the kernel, and the kernel reads its result as a tiled input".into(),
                span: g.span,
            })
            .collect(),
    };

    ctx.analyze_insts(&kernel.body)?;
    if ctx.lift_k_loop {
        check_plain_matmul(kernel)?;
    }

    let base_rank = ctx.max_grid_axis.map(|a| (a as usize) + 1).unwrap_or(1);
    let reduction_axis = if ctx.lift_k_loop {
        Some(base_rank as u8)
    } else {
        None
    };
    let grid_rank = if ctx.lift_k_loop {
        base_rank + 1
    } else {
        base_rank
    };

    let mut ordered_specs = Vec::new();
    for p in &kernel.params {
        if let Some(mut spec) = ctx.specs.remove(&p.name) {
            let mut had_unbounded_loop_iv = false;
            for (dim_idx, expr) in spec.index_map_exprs.iter_mut().enumerate() {
                if expr == "__loop_iv__" {
                    if let Some(k_ax) = reduction_axis {
                        *expr = format!("pid_{k_ax}");
                        if !spec.grid_axes.contains(&k_ax) {
                            spec.grid_axes.push(k_ax);
                        }
                    } else {
                        *expr = "0".to_string();
                        had_unbounded_loop_iv = true;
                        if !spec.dynamic_loop_axes.contains(&dim_idx) {
                            spec.dynamic_loop_axes.push(dim_idx);
                        }
                    }
                }
            }
            if had_unbounded_loop_iv {
                spec.memory_space = MemorySpace::Hbm;
                ctx.tier_reasons.push(TierReason {
                    tier: LoweringTier::Tier2DynamicPallas,
                    construct: format!("loop-indexed load on `{}`", spec.param_name),
                    reason: "Pointer advances inside a general loop-carried region; binding tensor in HBM for `pl.ds` dynamic slicing inside `jax.lax.fori_loop`".into(),
                    span: spec.span,
                });
            }
            ordered_specs.push(spec);
        }
    }

    Ok(AffineRecoveryResult {
        specs: ordered_specs,
        grid_rank,
        reduction_axis,
        has_loop_carried_compute: ctx.has_loop_carried_compute,
        tiling: None,
        tier_reasons: ctx.tier_reasons,
    })
}

impl<'a> RecoveryCtx<'a> {
    fn analyze_insts(&mut self, insts: &[Inst]) -> Result<(), Diagnostic> {
        for inst in insts {
            let val = match &inst.op {
                Op::Param(name) => {
                    if self.ptr_params.contains(name.as_str()) {
                        SymVal::Ptr {
                            base: name.clone(),
                            offset: AffineExpr::zero(),
                        }
                    } else {
                        SymVal::Affine(AffineExpr::atom(AffineAtom::Symbol(name.clone())))
                    }
                }
                Op::ConstInt(v) => SymVal::Affine(AffineExpr::constant(*v)),
                Op::ProgramId { axis } => {
                    self.max_grid_axis = Some(self.max_grid_axis.map_or(*axis, |m| m.max(*axis)));
                    SymVal::Affine(AffineExpr::atom(AffineAtom::ProgramId(*axis)))
                }
                Op::Arange { start, end } => {
                    let end_str = match end {
                        DimExpr::Const(n) => n.to_string(),
                        DimExpr::Param(p) => p.clone(),
                    };
                    SymVal::Affine(AffineExpr::atom(AffineAtom::Arange {
                        start: *start,
                        end: end_str,
                        dim: 0,
                    }))
                }
                Op::ExpandDims { value, .. }
                | Op::BroadcastTo { value, .. }
                | Op::Reshape { value, .. } => eval_reshape(self.env.get(value), inst),
                Op::MakeBlockPtr {
                    base,
                    offsets,
                    block_shape,
                    strides,
                    ..
                } => eval_make_block_ptr(&self.env, *base, offsets, strides, block_shape),
                Op::Advance { ptr, offsets } => eval_advance(&self.env, *ptr, offsets),
                Op::Add(lhs, rhs) => eval_add(self.env.get(lhs), self.env.get(rhs)),
                Op::Sub(lhs, rhs) => eval_sub(self.env.get(lhs), self.env.get(rhs)),
                Op::Mul(lhs, rhs) => eval_mul(self.env.get(lhs), self.env.get(rhs)),
                Op::Neg(v) => match self.env.get(v) {
                    Some(SymVal::Affine(e)) => SymVal::Affine(e.negate()),
                    _ => SymVal::NonAffine {
                        base_hint: None,
                        reason: "negation of non-affine expression".into(),
                    },
                },
                Op::Load { ptr, .. } => {
                    self.record_access(*ptr, RefRole::Input, inst.span)?;
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "data-dependent value loaded from HBM (`tl.load`)".into(),
                    }
                }
                Op::Store { ptr, .. } => {
                    self.record_access(*ptr, RefRole::Output, inst.span)?;
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "store produces void".into(),
                    }
                }
                Op::Atomic { kind, ptr, .. } => {
                    self.record_access(*ptr, RefRole::InOut, inst.span)?;
                    if let Some(base) = base_of_sym(self.env.get(ptr)) {
                        if let Some(spec) = self.specs.get_mut(&base) {
                            spec.memory_space = MemorySpace::Hbm;
                        }
                    }
                    self.tier_reasons.push(TierReason {
                        tier: LoweringTier::Tier3XlaFallback,
                        construct: format!("tl.atomic_{}", kind.as_str()),
                        reason: "TPU Mosaic lacks GPU-style lock-free HBM atomics; lowering via Tier 3 XLA scatter / serialized update".into(),
                        span: inst.span,
                    });
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "atomic return value".into(),
                    }
                }
                Op::For { .. } => {
                    self.analyze_for(inst)?;
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "for region result tuple".into(),
                    }
                }
                Op::If {
                    then_body,
                    then_yield,
                    else_body,
                    else_yield,
                    ..
                } => {
                    self.tier_reasons.push(TierReason {
                        tier: LoweringTier::Tier2DynamicPallas,
                        construct: "runtime `if` branch".into(),
                        reason: "Non-constexpr branch lowers to Tier 2 `jax.lax.cond`".into(),
                        span: inst.span,
                    });
                    self.analyze_insts(then_body)?;
                    self.analyze_insts(else_body)?;
                    let merged: Vec<SymVal> = then_yield
                        .iter()
                        .zip(else_yield.iter())
                        .map(|(t, e)| match (self.env.get(t), self.env.get(e)) {
                            (Some(t), Some(e)) if t == e => t.clone(),
                            (t, _) => SymVal::NonAffine {
                                base_hint: base_of_sym(t),
                                reason: "value chosen by a runtime `if`".into(),
                            },
                        })
                        .collect();
                    self.region_results.insert(inst.id, merged);
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "if region result tuple".into(),
                    }
                }
                Op::While {
                    carries,
                    cond_body,
                    body,
                    yielded,
                    ..
                } => {
                    self.tier_reasons.push(TierReason {
                        tier: LoweringTier::Tier2DynamicPallas,
                        construct: "`while` loop".into(),
                        reason: "Data-dependent `while` loop lowers to Tier 2 `jax.lax.while_loop`"
                            .into(),
                        span: inst.span,
                    });
                    self.has_loop_carried_compute = true;
                    // Iterations are not counted, so only carries that never change stay known.
                    let mut out_vals = Vec::with_capacity(carries.len());
                    for (c, y) in carries.iter().zip(yielded) {
                        let init = self.env.get(&c.init);
                        let val = match init {
                            Some(v) if *y == c.block_arg => v.clone(),
                            _ => SymVal::NonAffine {
                                base_hint: base_of_sym(init),
                                reason: "value changes inside a `while` loop".into(),
                            },
                        };
                        self.env.insert(c.block_arg, val.clone());
                        out_vals.push(val);
                    }
                    self.analyze_insts(cond_body)?;
                    self.analyze_insts(body)?;
                    self.region_results.insert(inst.id, out_vals);
                    SymVal::NonAffine {
                        base_hint: None,
                        reason: "while region result tuple".into(),
                    }
                }
                Op::ExtractCarry { source, index } => self
                    .region_results
                    .get(source)
                    .and_then(|vals| vals.get(*index))
                    .cloned()
                    .unwrap_or(SymVal::NonAffine {
                        base_hint: None,
                        reason: "extracted carry value".into(),
                    }),
                _ => SymVal::NonAffine {
                    base_hint: None,
                    reason: "non-affine arithmetic or math operation".into(),
                },
            };
            self.env.insert(inst.id, val);
        }
        Ok(())
    }

    /// Express loop-carried pointers and integers as `init + iteration * step`, then analyze the
    /// body. `AffineAtom::LoopIv` always means the iteration number 0, 1, 2, ...; the induction
    /// variable itself is `start + iteration * step`.
    fn analyze_for(&mut self, inst: &Inst) -> Result<(), Diagnostic> {
        let Op::For {
            iv,
            iv_name,
            start,
            step,
            carries,
            body,
            yielded,
            ..
        } = &inst.op
        else {
            unreachable!("analyze_for is only called on loops")
        };
        if is_pure_matmul_k_loop(body) {
            self.lift_k_loop = true;
        } else {
            self.has_loop_carried_compute = true;
        }

        let iteration = AffineExpr::atom(AffineAtom::LoopIv(iv_name.clone()));
        let times_iteration = |step: &AffineExpr| -> Option<AffineExpr> {
            let is_invariant = step
                .terms
                .keys()
                .all(|a| matches!(a, AffineAtom::Symbol(_)));
            // A single product such as `BLOCK_K * N`; sums have no single stride to match.
            let is_product = step.terms.len() + usize::from(step.const_offset != 0) <= 1;
            (is_invariant && is_product).then(|| {
                if step.is_zero() {
                    return AffineExpr::zero();
                }
                let mut terms = BTreeMap::new();
                terms.insert(
                    AffineAtom::LoopIv(iv_name.clone()),
                    factors_to_coeff(expr_scalar_factors(step)),
                );
                AffineExpr {
                    terms,
                    const_offset: 0,
                }
            })
        };
        let iv_val = match (self.env.get(start), self.env.get(step)) {
            (Some(SymVal::Affine(start)), Some(SymVal::Affine(step))) => {
                times_iteration(step).map(|i| SymVal::Affine(start.add(&i)))
            }
            _ => None,
        }
        .unwrap_or(SymVal::NonAffine {
            base_hint: None,
            reason: "loop start or step is not a simple value".into(),
        });

        // Step A: run the body once symbolically, with every carry starting from zero, to measure
        // how much each one moves per iteration.
        let mut probe_env = self.env.clone();
        probe_env.insert(*iv, SymVal::Affine(iteration));
        for c in carries {
            let zeroed = match self.env.get(&c.init) {
                Some(SymVal::Ptr { base, .. }) => SymVal::Ptr {
                    base: base.clone(),
                    offset: AffineExpr::zero(),
                },
                Some(SymVal::BlockPtr {
                    base,
                    block_shape,
                    offsets,
                }) => SymVal::BlockPtr {
                    base: base.clone(),
                    block_shape: block_shape.clone(),
                    offsets: vec![AffineExpr::zero(); offsets.len()],
                },
                Some(SymVal::Affine(_)) => SymVal::Affine(AffineExpr::zero()),
                Some(other) => other.clone(),
                None => SymVal::NonAffine {
                    base_hint: None,
                    reason: "untracked loop carry".into(),
                },
            };
            probe_env.insert(c.block_arg, zeroed);
        }
        eval_insts_pure(body, &self.ptr_params, &mut probe_env);

        // Step B: bind the closed forms. A carry that moves is unknown once the loop has ended,
        // because the number of iterations is a runtime value.
        self.env.insert(*iv, iv_val);
        let mut after_loop = Vec::with_capacity(carries.len());
        for (c, yield_id) in carries.iter().zip(yielded) {
            let init = self.env.get(&c.init);
            let advance = |init: &AffineExpr, delta: &AffineExpr| {
                times_iteration(delta).map(|i| init.add(&i))
            };
            let closed_form = match (init, probe_env.get(yield_id)) {
                (
                    Some(SymVal::Ptr { base, offset }),
                    Some(SymVal::Ptr {
                        base: y_base,
                        offset: delta,
                    }),
                ) if base == y_base => advance(offset, delta).map(|offset| SymVal::Ptr {
                    base: base.clone(),
                    offset,
                }),
                (
                    Some(SymVal::BlockPtr {
                        base,
                        block_shape,
                        offsets,
                    }),
                    Some(SymVal::BlockPtr {
                        base: y_base,
                        offsets: deltas,
                        ..
                    }),
                ) if base == y_base => offsets
                    .iter()
                    .zip(deltas)
                    .map(|(o, d)| advance(o, d))
                    .collect::<Option<Vec<_>>>()
                    .map(|offsets| SymVal::BlockPtr {
                        base: base.clone(),
                        block_shape: block_shape.clone(),
                        offsets,
                    }),
                (Some(SymVal::Affine(init)), Some(SymVal::Affine(delta))) => {
                    advance(init, delta).map(SymVal::Affine)
                }
                // Already unknown before the loop: keep the original explanation.
                (Some(unknown @ SymVal::NonAffine { .. }), _) => Some(unknown.clone()),
                _ => None,
            }
            .unwrap_or_else(|| SymVal::NonAffine {
                base_hint: base_of_sym(init),
                reason: "value changes unpredictably between loop iterations".into(),
            });
            after_loop.push(if init == Some(&closed_form) {
                closed_form.clone()
            } else {
                SymVal::NonAffine {
                    base_hint: base_of_sym(init),
                    reason: "value left over from a loop with a runtime iteration count".into(),
                }
            });
            self.env.insert(c.block_arg, closed_form);
        }

        // Step C: analyze the body with the closed forms.
        self.loops.push(*iv);
        self.analyze_insts(body)?;
        self.loops.pop();
        self.region_results.insert(inst.id, after_loop);
        Ok(())
    }

    fn record_access(
        &mut self,
        ptr_id: ValueId,
        role: RefRole,
        span: Span,
    ) -> Result<(), Diagnostic> {
        match self.env.get(&ptr_id).cloned() {
            Some(SymVal::Ptr { base, offset }) => {
                let spec = synthesize_block_spec(&base, &offset, role, span, &self.consts)?;
                self.add_spec(spec)
            }
            Some(SymVal::BlockPtr {
                base,
                block_shape,
                offsets,
            }) => {
                let spec = synthesize_block_spec_from_block_ptr(
                    &base,
                    &block_shape,
                    &offsets,
                    role,
                    span,
                )?;
                self.add_spec(spec)
            }
            Some(SymVal::NonAffine { base_hint, reason }) => {
                Err(Diagnostic::NonAffineAccess {
                    ptr_expr: base_hint.unwrap_or_else(|| ptr_id.to_string()),
                    reason: format!(
                        "{reason}; TPU Mosaic DMA requires statically affine BlockSpec(block_shape, index_map). Only `table_ptr + f(loaded indices)` can be gathered ahead of the kernel"
                    ),
                    span,
                })
            }
            None => Err(Diagnostic::NonAffineAccess {
                ptr_expr: format!("{ptr_id}"),
                reason: "memory access does not resolve to a base pointer parameter".into(),
                span,
            }),
            Some(SymVal::Affine(_)) => Err(Diagnostic::NonAffineAccess {
                ptr_expr: format!("{ptr_id}"),
                reason: "memory access does not resolve to a base pointer parameter + offset"
                    .into(),
                span,
            }),
        }
    }

    fn add_spec(&mut self, spec: BlockSpec) -> Result<(), Diagnostic> {
        let unsupported = |reason: &str| {
            Err(Diagnostic::UnsupportedConstruct {
                construct: format!("access to `{}`", spec.param_name),
                reason: reason.into(),
                span: spec.span,
            })
        };
        if self.loops.len() > 1 && spec.index_map_exprs.iter().any(|e| e == "__loop_iv__") {
            return unsupported("Blocks that move inside nested loops are not supported");
        }
        // Each array gets one BlockSpec, so every access must use the same block.
        if self.specs.get(&spec.param_name).is_some_and(|s| {
            s.block_shape != spec.block_shape || s.index_map_exprs != spec.index_map_exprs
        }) {
            return unsupported("The kernel reads or writes two different blocks of this array");
        }
        self.specs
            .entry(spec.param_name.clone())
            .and_modify(|existing| {
                if existing.role != spec.role {
                    existing.role = RefRole::InOut;
                }
                if spec.memory_space == MemorySpace::Hbm {
                    existing.memory_space = MemorySpace::Hbm;
                }
                for ax in &spec.dynamic_loop_axes {
                    if !existing.dynamic_loop_axes.contains(ax) {
                        existing.dynamic_loop_axes.push(*ax);
                    }
                }
            })
            .or_insert(spec);
        Ok(())
    }
}

/// Lifted K-loops are emitted as `c += a @ b`, so anything else the kernel computes would be lost.
fn check_plain_matmul(kernel: &Kernel) -> Result<(), Diagnostic> {
    fn collect<'a>(insts: &'a [Inst], defs: &mut HashMap<ValueId, &'a Inst>) {
        for inst in insts {
            defs.insert(inst.id, inst);
            if let Op::For { body, .. } = &inst.op {
                collect(body, defs);
            }
        }
    }
    let mut defs = HashMap::new();
    collect(&kernel.body, &mut defs);
    let op = |id: &ValueId| defs.get(id).map(|i| &i.op);
    let origins = trace_pointer_origins(kernel);
    let inputs: Vec<&str> = kernel
        .params
        .iter()
        .map(|p| p.name.as_str())
        .filter(|n| {
            defs.values().any(|i| {
                matches!(&i.op, Op::Load { ptr, .. } if origins.get(ptr).is_some_and(|o| o == n))
            })
        })
        .collect();

    // Masks that only keep indices inside the matrix are implied by whole-block tiling.
    fn is_bounds_mask(id: &ValueId, defs: &HashMap<ValueId, &Inst>) -> bool {
        match defs.get(id).map(|i| &i.op) {
            Some(Op::BitAnd(a, b)) => is_bounds_mask(a, defs) && is_bounds_mask(b, defs),
            Some(
                Op::BroadcastTo { value, .. }
                | Op::ExpandDims { value, .. }
                | Op::Reshape { value, .. },
            ) => is_bounds_mask(value, defs),
            Some(Op::Cmp { op, rhs, .. }) => matches!(
                (op, defs.get(rhs).map(|i| &i.op)),
                (CmpOp::Lt, Some(Op::Param(_))) | (CmpOp::Ge, Some(Op::ConstInt(0)))
            ),
            _ => false,
        }
    }
    let bounds_only = |m: &Option<ValueId>| m.as_ref().is_none_or(|m| is_bounds_mask(m, &defs));
    let loads = |id: &ValueId, name: Option<&&str>| {
        matches!(op(id), Some(Op::Load { ptr, mask, .. })
            if origins.get(ptr).map(String::as_str) == name.copied() && bounds_only(mask))
    };
    let is_plain = || -> Option<bool> {
        let mut stores = kernel.body.iter().filter_map(|i| match &i.op {
            Op::Store { value, mask, .. } => Some((value, mask)),
            _ => None,
        });
        let (Some((value, mask)), None) = (stores.next(), stores.next()) else {
            return None;
        };
        let Op::ExtractCarry { source, index } = op(value)? else {
            return None;
        };
        let Op::For {
            carries, yielded, ..
        } = op(source)?
        else {
            return None;
        };
        let carry = carries.get(*index)?;
        let (lhs, rhs) = match op(yielded.get(*index)?)? {
            Op::Add(a, b) => match (op(a), op(b)) {
                (
                    Some(Op::Dot {
                        lhs,
                        rhs,
                        acc: None,
                    }),
                    _,
                ) if *b == carry.block_arg => (lhs, rhs),
                (
                    _,
                    Some(Op::Dot {
                        lhs,
                        rhs,
                        acc: None,
                    }),
                ) if *a == carry.block_arg => (lhs, rhs),
                _ => return None,
            },
            Op::Dot { lhs, rhs, acc } if *acc == Some(carry.block_arg) => (lhs, rhs),
            _ => return None,
        };
        Some(
            inputs.len() == 2
                && matches!(op(&carry.init)?, Op::Zeros { .. })
                && loads(lhs, inputs.first())
                && loads(rhs, inputs.get(1))
                && bounds_only(mask),
        )
    };
    if is_plain() == Some(true) {
        return Ok(());
    }
    let span = kernel
        .body
        .iter()
        .find(|i| matches!(i.op, Op::For { .. }))
        .map_or(kernel.span, |i| i.span);
    Err(Diagnostic::UnsupportedConstruct {
        construct: "matmul loop".into(),
        reason: "Only `acc += tl.dot(a, b)` from a zero `acc`, stored unchanged, can be lowered. Any other work on the operands or result would be dropped".into(),
        span,
    })
}

fn is_pure_matmul_k_loop(body: &[Inst]) -> bool {
    let mut has_dot = false;
    for inst in body {
        match &inst.op {
            Op::Dot { .. } => has_dot = true,
            Op::Store { .. }
            | Op::Atomic { .. }
            | Op::Exp(_)
            | Op::Exp2(_)
            | Op::Max { .. }
            | Op::Sum { .. }
            | Op::If { .. }
            | Op::While { .. }
            | Op::For { .. } => return false,
            _ => {}
        }
    }
    has_dot
}

fn eval_insts_pure(insts: &[Inst], ptr_params: &HashSet<&str>, env: &mut HashMap<ValueId, SymVal>) {
    for inst in insts {
        let val = match &inst.op {
            Op::Param(name) => {
                if ptr_params.contains(name.as_str()) {
                    SymVal::Ptr {
                        base: name.clone(),
                        offset: AffineExpr::zero(),
                    }
                } else {
                    SymVal::Affine(AffineExpr::atom(AffineAtom::Symbol(name.clone())))
                }
            }
            Op::ConstInt(v) => SymVal::Affine(AffineExpr::constant(*v)),
            Op::ProgramId { axis } => {
                SymVal::Affine(AffineExpr::atom(AffineAtom::ProgramId(*axis)))
            }
            Op::Arange { start, end } => {
                let end_str = match end {
                    DimExpr::Const(n) => n.to_string(),
                    DimExpr::Param(p) => p.clone(),
                };
                SymVal::Affine(AffineExpr::atom(AffineAtom::Arange {
                    start: *start,
                    end: end_str,
                    dim: 0,
                }))
            }
            Op::ExpandDims { value, .. }
            | Op::BroadcastTo { value, .. }
            | Op::Reshape { value, .. } => eval_reshape(env.get(value), inst),
            Op::MakeBlockPtr {
                base,
                offsets,
                block_shape,
                strides,
                ..
            } => eval_make_block_ptr(env, *base, offsets, strides, block_shape),
            Op::Advance { ptr, offsets } => eval_advance(env, *ptr, offsets),
            Op::Add(lhs, rhs) => eval_add(env.get(lhs), env.get(rhs)),
            Op::Sub(lhs, rhs) => eval_sub(env.get(lhs), env.get(rhs)),
            Op::Mul(lhs, rhs) => eval_mul(env.get(lhs), env.get(rhs)),
            Op::Neg(v) => match env.get(v) {
                Some(SymVal::Affine(e)) => SymVal::Affine(e.negate()),
                _ => SymVal::NonAffine {
                    base_hint: None,
                    reason: "non-affine".into(),
                },
            },
            _ => SymVal::NonAffine {
                base_hint: None,
                reason: "non-affine".into(),
            },
        };
        env.insert(inst.id, val);
    }
}

/// Track which tile dimension each `arange` varies along through unit-dimension reshapes.
/// Dimensions count from the end, which is how NumPy broadcasting lines operands up.
fn eval_reshape(val: Option<&SymVal>, inst: &Inst) -> SymVal {
    let non_affine = |val: Option<&SymVal>| SymVal::NonAffine {
        base_hint: base_of_sym(val),
        reason: "reshaped index is not a simple per-dimension range".into(),
    };
    let Some(val) = val else {
        return non_affine(None);
    };
    let rank = inst.ty.tile_shape().map_or(0, <[DimExpr]>::len);
    let remap = |expr: &AffineExpr| -> Option<AffineExpr> {
        let mut terms = BTreeMap::new();
        for (atom, coeff) in &expr.terms {
            let atom = match atom {
                AffineAtom::Arange { start, end, dim } => AffineAtom::Arange {
                    start: *start,
                    end: end.clone(),
                    dim: match &inst.op {
                        Op::ExpandDims { axis, .. } if rank.checked_sub(axis + 1)? <= *dim => {
                            dim + 1
                        }
                        // Only `[n] -> [1, .., n, .., 1]` keeps a range on one dimension.
                        Op::Reshape { shape, .. } => {
                            let mut wide = shape
                                .iter()
                                .rev()
                                .enumerate()
                                .filter(|(_, d)| **d != DimExpr::Const(1));
                            match (wide.next(), wide.next()) {
                                (Some((pos, _)), None) => pos,
                                _ => return None,
                            }
                        }
                        _ => *dim,
                    },
                },
                other => other.clone(),
            };
            terms.insert(atom, coeff.clone());
        }
        Some(AffineExpr {
            terms,
            const_offset: expr.const_offset,
        })
    };
    match val {
        SymVal::Affine(e) => remap(e).map(SymVal::Affine),
        SymVal::Ptr { base, offset } => remap(offset).map(|offset| SymVal::Ptr {
            base: base.clone(),
            offset,
        }),
        other => Some(other.clone()),
    }
    .unwrap_or_else(|| non_affine(Some(val)))
}

fn eval_make_block_ptr(
    env: &HashMap<ValueId, SymVal>,
    base: ValueId,
    offsets: &[ValueId],
    strides: &[ValueId],
    block_shape: &[DimExpr],
) -> SymVal {
    let base_name = match env.get(&base) {
        Some(SymVal::Ptr { base, offset }) if offset.is_zero() => base.clone(),
        other => {
            return SymVal::NonAffine {
                base_hint: base_of_sym(other),
                reason: "make_block_ptr base is not a plain device pointer".into(),
            }
        }
    };
    let non_affine = |reason: &str| SymVal::NonAffine {
        base_hint: Some(base_name.clone()),
        reason: reason.into(),
    };
    let literal = |id: &ValueId| match env.get(id) {
        Some(SymVal::Affine(e)) if e.terms.is_empty() => Some(e.const_offset),
        _ => None,
    };
    if let Some((last, outer)) = strides.split_last() {
        let last_is_contiguous = literal(last).is_none_or(|v| v == 1);
        if !last_is_contiguous || outer.iter().any(|s| literal(s) == Some(1)) {
            return non_affine("block pointer strides are not row-major");
        }
    }
    let mut off_exprs = Vec::with_capacity(offsets.len());
    for o in offsets {
        match env.get(o) {
            Some(SymVal::Affine(e)) => off_exprs.push(e.clone()),
            _ => return non_affine("block pointer offset is non-affine"),
        }
    }
    SymVal::BlockPtr {
        base: base_name,
        block_shape: block_shape.to_vec(),
        offsets: off_exprs,
    }
}

fn eval_advance(env: &HashMap<ValueId, SymVal>, ptr: ValueId, delta_ids: &[ValueId]) -> SymVal {
    let non_affine = |reason: &str| SymVal::NonAffine {
        base_hint: base_of_sym(env.get(&ptr)),
        reason: reason.into(),
    };
    let Some(SymVal::BlockPtr {
        base,
        block_shape,
        offsets,
    }) = env.get(&ptr)
    else {
        return non_affine("tl.advance target is not a block pointer");
    };

    let mut next_offsets = offsets.clone();
    for (off, delta_id) in next_offsets.iter_mut().zip(delta_ids.iter()) {
        match env.get(delta_id) {
            Some(SymVal::Affine(d)) => *off = off.add(d),
            _ => return non_affine("tl.advance offset is non-affine"),
        }
    }
    SymVal::BlockPtr {
        base: base.clone(),
        block_shape: block_shape.clone(),
        offsets: next_offsets,
    }
}

fn base_of_sym(val: Option<&SymVal>) -> Option<String> {
    match val {
        Some(SymVal::Ptr { base, .. }) | Some(SymVal::BlockPtr { base, .. }) => Some(base.clone()),
        Some(SymVal::NonAffine { base_hint, .. }) => base_hint.clone(),
        _ => None,
    }
}

fn eval_add(lhs: Option<&SymVal>, rhs: Option<&SymVal>) -> SymVal {
    match (lhs, rhs) {
        (Some(SymVal::Ptr { base, offset }), Some(SymVal::Affine(e)))
        | (Some(SymVal::Affine(e)), Some(SymVal::Ptr { base, offset })) => SymVal::Ptr {
            base: base.clone(),
            offset: offset.add(e),
        },
        (Some(SymVal::Affine(a)), Some(SymVal::Affine(b))) => SymVal::Affine(a.add(b)),
        (Some(SymVal::Ptr { base, .. }), Some(SymVal::NonAffine { reason, .. }))
        | (Some(SymVal::NonAffine { reason, .. }), Some(SymVal::Ptr { base, .. })) => {
            SymVal::NonAffine {
                base_hint: Some(base.clone()),
                reason: format!("pointer `{base}` offset depends on {reason}"),
            }
        }
        (Some(SymVal::NonAffine { base_hint, reason }), _)
        | (_, Some(SymVal::NonAffine { base_hint, reason })) => SymVal::NonAffine {
            base_hint: base_hint.clone(),
            reason: reason.clone(),
        },
        _ => SymVal::NonAffine {
            base_hint: None,
            reason: "cannot add two base pointers".into(),
        },
    }
}

fn eval_sub(lhs: Option<&SymVal>, rhs: Option<&SymVal>) -> SymVal {
    match (lhs, rhs) {
        (Some(SymVal::Ptr { base, offset }), Some(SymVal::Affine(e))) => SymVal::Ptr {
            base: base.clone(),
            offset: offset.add(&e.negate()),
        },
        (Some(SymVal::Affine(a)), Some(SymVal::Affine(b))) => SymVal::Affine(a.add(&b.negate())),
        (Some(SymVal::Ptr { base, .. }), Some(SymVal::NonAffine { reason, .. })) => {
            SymVal::NonAffine {
                base_hint: Some(base.clone()),
                reason: format!("pointer `{base}` offset depends on {reason}"),
            }
        }
        (Some(SymVal::NonAffine { base_hint, reason }), _)
        | (_, Some(SymVal::NonAffine { base_hint, reason })) => SymVal::NonAffine {
            base_hint: base_hint.clone(),
            reason: reason.clone(),
        },
        _ => SymVal::NonAffine {
            base_hint: None,
            reason: "unsupported pointer subtraction".into(),
        },
    }
}

fn eval_mul(lhs: Option<&SymVal>, rhs: Option<&SymVal>) -> SymVal {
    match (lhs, rhs) {
        (Some(SymVal::Affine(a)), Some(SymVal::Affine(b))) => match a.mul(b) {
            Some(prod) => SymVal::Affine(prod),
            None => SymVal::NonAffine {
                base_hint: None,
                reason: "non-linear multiplication of two index/grid terms".into(),
            },
        },
        (Some(SymVal::NonAffine { base_hint, reason }), _)
        | (_, Some(SymVal::NonAffine { base_hint, reason })) => SymVal::NonAffine {
            base_hint: base_hint.clone(),
            reason: reason.clone(),
        },
        _ => SymVal::NonAffine {
            base_hint: None,
            reason: "cannot multiply a device pointer".into(),
        },
    }
}

fn coeff_factors(coeff: &AffineCoeff) -> Vec<String> {
    let factors = match coeff {
        AffineCoeff::Const(1) => vec![],
        AffineCoeff::Const(c) => vec![c.to_string()],
        AffineCoeff::Symbolic(syms) => syms.clone(),
    };
    normalize_factors(factors)
}

/// Canonical stride product: one folded integer plus sorted symbols, so `128 * 128 * K` and
/// `16384 * K` compare equal. TTIR needs this because `tl.constexpr` values arrive as literals.
fn normalize_factors(mut factors: Vec<String>) -> Vec<String> {
    factors.sort();
    if factors.iter().any(|f| f.contains('+')) {
        return factors; // a sum of products, not a single product
    }
    let mut product: i64 = 1;
    let mut out = Vec::new();
    for f in factors {
        match f.parse::<i64>().ok().and_then(|n| product.checked_mul(n)) {
            Some(p) => product = p,
            None => out.push(f),
        }
    }
    if product != 1 {
        out.insert(0, product.to_string());
    }
    out
}

/// Sort key for tensor-dimension order: more symbolic strides first, then larger literal strides.
fn stride_rank(factors: &[String]) -> (usize, i64) {
    let literal = factors.iter().find_map(|f| f.parse().ok()).unwrap_or(1);
    let symbols = factors.iter().filter(|f| f.parse::<i64>().is_err()).count();
    (symbols, literal)
}

fn expr_scalar_factors(expr: &AffineExpr) -> Vec<String> {
    let mut factors = Vec::new();
    if expr.terms.is_empty() {
        if expr.const_offset != 0 && expr.const_offset != 1 {
            factors.push(expr.const_offset.to_string());
        }
        return factors;
    }
    for (atom, coeff) in &expr.terms {
        if let AffineAtom::Symbol(name) = atom {
            factors.push(name.clone());
        }
        factors.extend(coeff_factors(coeff));
    }
    normalize_factors(factors)
}

fn factors_to_coeff(factors: Vec<String>) -> AffineCoeff {
    if factors.is_empty() {
        AffineCoeff::Const(1)
    } else if factors.len() == 1 {
        if let Ok(n) = factors[0].parse::<i64>() {
            return AffineCoeff::Const(n);
        }
        AffineCoeff::Symbolic(factors)
    } else {
        AffineCoeff::Symbolic(factors)
    }
}

fn synthesize_block_spec_from_block_ptr(
    base: &str,
    block_shape: &[DimExpr],
    offsets: &[AffineExpr],
    role: RefRole,
    span: Span,
) -> Result<BlockSpec, Diagnostic> {
    let mut index_map_exprs = Vec::with_capacity(block_shape.len());
    let mut grid_axes = Vec::new();

    for (dim_idx, dim) in block_shape.iter().enumerate() {
        // Each offset must be zero, or move by exactly one block per program or iteration.
        let whole_block = normalize_factors(vec![dim.to_string()]);
        let off = offsets.get(dim_idx);
        let mut terms = off.into_iter().flat_map(|o| &o.terms);
        let index = match (
            terms.next(),
            terms.next(),
            off.map_or(0, |o| o.const_offset),
        ) {
            (None, _, 0) => Some("0".to_string()),
            (Some((atom, coeff)), None, 0) if coeff_factors(coeff) == whole_block => match atom {
                AffineAtom::ProgramId(axis) => {
                    grid_axes.push(*axis);
                    Some(format!("pid_{axis}"))
                }
                AffineAtom::LoopIv(_) => Some("__loop_iv__".to_string()),
                _ => None,
            },
            _ => None,
        };
        let Some(index) = index else {
            return Err(Diagnostic::NonAffineAccess {
                ptr_expr: base.to_string(),
                reason: format!(
                    "the block pointer offset for dimension {dim_idx} is not a whole number of `{dim}` blocks"
                ),
                span,
            });
        };
        index_map_exprs.push(index);
    }

    Ok(BlockSpec {
        param_name: base.to_string(),
        role,
        memory_space: MemorySpace::Vmem,
        block_shape: block_shape.to_vec(),
        index_map_exprs,
        grid_axes,
        dynamic_loop_axes: Vec::new(),
        span,
    })
}

/// Evaluate a stride product. Runtime values count as "large": kernels pass row lengths this way.
fn stride_value(factors: &[String], consts: &HashMap<String, i64>) -> Option<i128> {
    const RUNTIME: i128 = 1 << 20;
    factors.iter().try_fold(1i128, |acc, f| {
        if f.contains('+') {
            return None; // a sum of products has no single stride
        }
        let v = match f.parse::<i64>() {
            Ok(v) => v.into(),
            Err(_) => consts.get(f).map_or(RUNTIME, |&v| v.into()),
        };
        acc.checked_mul(v)
    })
}

fn synthesize_block_spec(
    base: &str,
    offset: &AffineExpr,
    role: RefRole,
    span: Span,
    consts: &HashMap<String, i64>,
) -> Result<BlockSpec, Diagnostic> {
    // An offset term that ends up in no BlockSpec dimension would silently read the wrong tile.
    let unrepresentable = |term: String| {
        Diagnostic::NonAffineAccess {
        ptr_expr: base.to_string(),
        reason: format!(
            "offset term {term} does not match any tile dimension, so no BlockSpec index_map can express it"
        ),
        span,
    }
    };
    if offset.const_offset != 0 {
        return Err(unrepresentable(format!("`{}`", offset.const_offset)));
    }

    let mut arange_dims: Vec<(String, Vec<String>, usize)> = Vec::new();
    let mut pid_terms: Vec<(u8, Vec<String>)> = Vec::new();
    let mut loop_iv_terms: Vec<(&str, Vec<String>)> = Vec::new();

    for (atom, coeff) in &offset.terms {
        match atom {
            AffineAtom::Arange { start, .. } if *start != 0 => {
                return Err(unrepresentable(format!("`arange` starting at {start}")));
            }
            AffineAtom::Arange { end, dim, .. } => {
                arange_dims.push((end.clone(), coeff_factors(coeff), *dim));
            }
            AffineAtom::ProgramId(axis) => {
                pid_terms.push((*axis, coeff_factors(coeff)));
            }
            AffineAtom::LoopIv(iv) => {
                loop_iv_terms.push((iv, coeff_factors(coeff)));
            }
            AffineAtom::Symbol(name) => return Err(unrepresentable(format!("`{name}`"))),
        }
    }

    arange_dims.sort_by(|a, b| {
        stride_rank(&b.1)
            .cmp(&stride_rank(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    if arange_dims.windows(2).any(|w| w[0].2 < w[1].2) {
        return Err(Diagnostic::UnsupportedConstruct {
            construct: format!("transposed access on `{base}`"),
            reason: "Tile dimensions are ordered differently from the tensor's strides; load the tile untransposed and apply `tl.trans`".into(),
            span,
        });
    }

    // The tile must be contiguous along its last dimension, and rows must not overlap.
    let misaligned = |what: &str| Diagnostic::NonAffineAccess {
        ptr_expr: base.to_string(),
        reason: format!("{what}, so no BlockSpec describes this tile"),
        span,
    };
    if arange_dims.windows(2).any(|w| w[0].2 == w[1].2) {
        return Err(misaligned(
            "two index ranges vary along the same tile dimension",
        ));
    }
    let mut inner_extent: i128 = 1;
    for (pos, (end, stride, _)) in arange_dims.iter().enumerate().rev() {
        let value = stride_value(stride, consts)
            .ok_or_else(|| misaligned("a tile stride is a sum of several values"))?;
        let is_last = pos + 1 == arange_dims.len();
        let is_runtime = stride
            .iter()
            .any(|f| f.parse::<i64>().is_err() && !consts.contains_key(f));
        if is_last && value != 1 && !is_runtime {
            return Err(misaligned("the tile skips or reverses elements"));
        }
        if !is_last && value < inner_extent {
            return Err(misaligned("rows of the tile overlap"));
        }
        let extent = stride_value(std::slice::from_ref(end), consts).unwrap_or(1);
        inner_extent = value.saturating_mul(extent);
    }

    let mut block_shape = Vec::new();
    let mut index_map_exprs = Vec::new();
    let mut grid_axes = Vec::new();
    let mut matched_pids: HashSet<u8> = HashSet::new();

    for (end_str, stride_factors, _) in &arange_dims {
        let dim = end_str
            .parse::<usize>()
            .map(DimExpr::Const)
            .unwrap_or_else(|_| DimExpr::Param(end_str.clone()));
        block_shape.push(dim);

        let mut expected = stride_factors.clone();
        expected.push(end_str.clone());
        let expected = normalize_factors(expected);

        if let Some((axis, _)) = pid_terms.iter().find(|(_, f)| *f == expected) {
            matched_pids.insert(*axis);
            grid_axes.push(*axis);
            index_map_exprs.push(format!("pid_{axis}"));
        } else if let Some(pos) = loop_iv_terms.iter().position(|(_, f)| f == &expected) {
            loop_iv_terms.remove(pos);
            index_map_exprs.push("__loop_iv__".to_string());
        } else {
            index_map_exprs.push("0".to_string());
        }
    }

    if let Some((iv, stride)) = loop_iv_terms.first() {
        return Err(unrepresentable(format!(
            "`{}` per iteration of loop `{iv}`",
            if stride.is_empty() {
                "1".to_string()
            } else {
                stride.join(" * ")
            }
        )));
    }

    // Handle mixed-rank row-wise Triton kernels (e.g. `X_ptr + pid_0 * row_stride + tl.arange(0, BLOCK_N)`):
    // an unmatched `ProgramId` with a non-unit stride denotes an outer unit-sliced dimension `(1, BLOCK_N)`.
    let mut unmatched_pids: Vec<(u8, Vec<String>)> = pid_terms
        .into_iter()
        .filter(|(ax, _)| !matched_pids.contains(ax))
        .collect();
    unmatched_pids.sort_by_key(|(ax, _)| *ax);

    for (axis, stride) in unmatched_pids.into_iter().rev() {
        // This program step selects a whole row, so it must not land inside the tile.
        if stride_value(&stride, consts).is_none_or(|v| v < inner_extent) {
            return Err(misaligned(&format!(
                "program_id({axis}) moves by less than one tile"
            )));
        }
        block_shape.insert(0, DimExpr::Const(1));
        index_map_exprs.insert(0, format!("pid_{axis}"));
        grid_axes.insert(0, axis);
    }

    if block_shape.is_empty() {
        block_shape.push(DimExpr::Const(1));
        index_map_exprs.push("0".to_string());
    }

    Ok(BlockSpec {
        param_name: base.to_string(),
        role,
        memory_space: MemorySpace::Vmem,
        block_shape,
        index_map_exprs,
        grid_axes,
        dynamic_loop_axes: Vec::new(),
        span,
    })
}
