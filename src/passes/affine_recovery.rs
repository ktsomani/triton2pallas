use crate::codegen::pallas::compute_live_compute_ids;
use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    AffineAtom, AffineCoeff, AffineExpr, CarryBinding, DimExpr, Inst, Kernel, LoweringTier, Op,
    ParamKind, ValueId,
};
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
    fn is_unit_row(&self) -> bool {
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
    pub retiled_rows: Option<usize>,
    pub tier_reasons: Vec<TierReason>,
}

/// Symbolic value tracked during pointer-expression and SCEV loop analysis.
#[derive(Debug, Clone)]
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
    strict_mosaic: bool,
    env: HashMap<ValueId, SymVal>,
    region_results: HashMap<ValueId, Vec<SymVal>>,
    specs: BTreeMap<String, BlockSpec>,
    max_grid_axis: Option<u8>,
    lift_k_loop: bool,
    has_loop_carried_compute: bool,
    tier_reasons: Vec<TierReason>,
}

/// Run affine + SCEV pointer recovery with 3-tier fallback enabled (default v0.3+ mode).
pub fn recover_block_specs(kernel: &Kernel) -> Result<AffineRecoveryResult, Diagnostic> {
    recover_block_specs_with_mode(kernel, false)
}

/// Run affine + SCEV pointer recovery. When `strict_mosaic` is `true`, non-affine gathers
/// return `Err(Diagnostic::NonAffineAccess)` instead of downgrading to Tier 2 HBM refs.
pub fn recover_block_specs_with_mode(
    kernel: &Kernel,
    strict_mosaic: bool,
) -> Result<AffineRecoveryResult, Diagnostic> {
    let ptr_params: HashSet<&str> = kernel
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Pointer { .. }))
        .map(|p| p.name.as_str())
        .collect();

    let mut ctx = RecoveryCtx {
        ptr_params,
        strict_mosaic,
        env: HashMap::new(),
        region_results: HashMap::new(),
        specs: BTreeMap::new(),
        max_grid_axis: None,
        lift_k_loop: false,
        has_loop_carried_compute: false,
        tier_reasons: Vec::new(),
    };

    ctx.analyze_insts(&kernel.body)?;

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
        retiled_rows: None,
        tier_reasons: ctx.tier_reasons,
    })
}

/// TPU auto-retiling pass: vectorizes 1-row-per-program `(1, BLOCK_N)` GPU kernels into
/// `(8, BLOCK_N)` tiles. Pallas rejects one-row tiles on TPU, so a kernel that has them but cannot
/// be retiled without changing its meaning is an error.
pub fn retile_for_tpu(
    kernel: &Kernel,
    recovery: &mut AffineRecoveryResult,
) -> Result<(), Diagnostic> {
    const TPU_SUBLANES: usize = 8;
    let Some(unit_row) = recovery.specs.iter().find(|s| s.is_unit_row()) else {
        return Ok(());
    };

    let blocker = if recovery.grid_rank != 1 || recovery.reduction_axis.is_some() {
        Some((
            "the kernel uses more than one grid axis".to_string(),
            unit_row.span,
        ))
    } else if let Some(s) = recovery
        .specs
        .iter()
        .find(|s| !s.is_unit_row() && !s.grid_axes.is_empty())
    {
        Some((
            format!(
                "`{}` is also indexed by program_id but is not a row tile",
                s.param_name
            ),
            s.span,
        ))
    } else {
        retile_blocker(kernel)
    };
    if let Some((why, span)) = blocker {
        return Err(Diagnostic::UnsupportedConstruct {
            construct: format!("one-row tile on `{}`", unit_row.param_name),
            reason: format!(
                "Pallas rejects (1, N) tiles on TPU, and this kernel cannot be widened to {TPU_SUBLANES} rows because {why}"
            ),
            span,
        });
    }

    for spec in recovery.specs.iter_mut().filter(|s| s.is_unit_row()) {
        spec.block_shape[0] = DimExpr::Const(TPU_SUBLANES);
    }
    recovery.retiled_rows = Some(TPU_SUBLANES);
    Ok(())
}

/// First computation that would mean something different on an `(8, N)` tile than on one row.
fn retile_blocker(kernel: &Kernel) -> Option<(String, Span)> {
    let live = compute_live_compute_ids(kernel);
    kernel
        .body
        .iter()
        .filter(|i| live.contains(&i.id))
        .find_map(|inst| {
            let why = match &inst.op {
                // Elementwise ops broadcast over the added row dimension.
                Op::Param(_)
                | Op::ConstInt(_)
                | Op::ConstFloat(_)
                | Op::ConstBool(_)
                | Op::Arange { .. }
                | Op::Load { .. }
                | Op::Store { .. }
                | Op::Add(..)
                | Op::Sub(..)
                | Op::Mul(..)
                | Op::Div(..)
                | Op::FloorDiv(..)
                | Op::Mod(..)
                | Op::BitAnd(..)
                | Op::BitOr(..)
                | Op::Maximum(..)
                | Op::Minimum(..)
                | Op::Neg(_)
                | Op::Not(_)
                | Op::Cmp { .. }
                | Op::Abs(_)
                | Op::Exp(_)
                | Op::Exp2(_)
                | Op::Log(_)
                | Op::Log2(_)
                | Op::Rsqrt(_)
                | Op::Sqrt(_)
                | Op::Sigmoid(_)
                | Op::Tanh(_)
                | Op::Cos(_)
                | Op::Sin(_)
                | Op::Floor(_)
                | Op::Ceil(_)
                | Op::Cast { .. }
                | Op::Where { .. } => return None,
                // Codegen moves an axis-0 reduction over the row to `axis=-1, keepdims=True`.
                Op::Sum { axis: Some(0), .. }
                | Op::Max { axis: Some(0), .. }
                | Op::Min { axis: Some(0), .. } => return None,
                Op::ProgramId { .. } => {
                    "it computes with program_id, which would no longer be the row number"
                }
                _ => "this operation assumes a single row",
            };
            Some((why.to_string(), inst.span))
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
                | Op::Reshape { value, .. } => eval_reshape(self.env.get(value), &inst.op),
                Op::MakeBlockPtr {
                    base,
                    offsets,
                    block_shape,
                    ..
                } => eval_make_block_ptr(&self.env, *base, offsets, block_shape),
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
                Op::For {
                    iv,
                    iv_name,
                    carries,
                    body,
                    yielded,
                    ..
                } => {
                    self.analyze_for(inst.id, *iv, iv_name, carries, body, yielded)?;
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
                        .map(|(t, _)| {
                            self.env.get(t).cloned().unwrap_or(SymVal::NonAffine {
                                base_hint: None,
                                reason: "runtime conditional yield".into(),
                            })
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
                    for c in carries {
                        let init_val =
                            self.env.get(&c.init).cloned().unwrap_or(SymVal::NonAffine {
                                base_hint: None,
                                reason: "while carry".into(),
                            });
                        self.env.insert(c.block_arg, init_val);
                    }
                    self.analyze_insts(cond_body)?;
                    self.analyze_insts(body)?;
                    let out_vals: Vec<SymVal> = yielded
                        .iter()
                        .map(|y| {
                            self.env.get(y).cloned().unwrap_or(SymVal::NonAffine {
                                base_hint: None,
                                reason: "while yield".into(),
                            })
                        })
                        .collect();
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

    /// Pillar 2 (SCEV): Detect loop-carried pointer recurrences (`a_ptrs += BLOCK_K`,
    /// `b_ptrs += BLOCK_K * N`, `tl.advance(ptr, (0, BLOCK_K))`) before analyzing the body.
    fn analyze_for(
        &mut self,
        for_id: ValueId,
        iv: ValueId,
        iv_name: &str,
        carries: &[CarryBinding],
        body: &[Inst],
        yielded: &[ValueId],
    ) -> Result<(), Diagnostic> {
        let is_matmul_k = is_pure_matmul_k_loop(body);
        if is_matmul_k {
            self.lift_k_loop = true;
        } else {
            self.has_loop_carried_compute = true;
        }

        // Step A: Pure symbolic probe to measure per-iteration pointer delta (SCEV recurrence).
        let mut probe_env = self.env.clone();
        probe_env.insert(
            iv,
            SymVal::Affine(AffineExpr::atom(AffineAtom::LoopIv(iv_name.to_string()))),
        );
        for c in carries {
            let probe_init = match self.env.get(&c.init) {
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
                Some(other) => other.clone(),
                None => SymVal::NonAffine {
                    base_hint: None,
                    reason: "untracked loop carry".into(),
                },
            };
            probe_env.insert(c.block_arg, probe_init);
        }
        eval_insts_pure(body, &self.ptr_params, &mut probe_env);

        // Step B: Bind loop IV and SCEV-closed-form pointer carries into real env.
        self.env.insert(
            iv,
            SymVal::Affine(AffineExpr::atom(AffineAtom::LoopIv(iv_name.to_string()))),
        );

        let mut final_carry_vals = Vec::with_capacity(carries.len());
        for (c, &yield_id) in carries.iter().zip(yielded.iter()) {
            let closed_form = match (self.env.get(&c.init), probe_env.get(&yield_id)) {
                (
                    Some(SymVal::Ptr {
                        base,
                        offset: init_offset,
                    }),
                    Some(SymVal::Ptr {
                        base: y_base,
                        offset: delta,
                    }),
                ) if base == y_base && !delta.is_zero() => {
                    let factors = expr_scalar_factors(delta);
                    let mut terms = BTreeMap::new();
                    terms.insert(
                        AffineAtom::LoopIv(iv_name.to_string()),
                        factors_to_coeff(factors),
                    );
                    let step_expr = AffineExpr {
                        terms,
                        const_offset: 0,
                    };
                    SymVal::Ptr {
                        base: base.clone(),
                        offset: init_offset.add(&step_expr),
                    }
                }
                (
                    Some(SymVal::BlockPtr {
                        base,
                        block_shape,
                        offsets: init_offsets,
                    }),
                    Some(SymVal::BlockPtr {
                        base: y_base,
                        offsets: delta_offsets,
                        ..
                    }),
                ) if base == y_base => {
                    let mut updated = init_offsets.clone();
                    for (dim_off, delta) in updated.iter_mut().zip(delta_offsets.iter()) {
                        if !delta.is_zero() {
                            let factors = expr_scalar_factors(delta);
                            let mut terms = BTreeMap::new();
                            terms.insert(
                                AffineAtom::LoopIv(iv_name.to_string()),
                                factors_to_coeff(factors),
                            );
                            *dim_off = dim_off.add(&AffineExpr {
                                terms,
                                const_offset: 0,
                            });
                        }
                    }
                    SymVal::BlockPtr {
                        base: base.clone(),
                        block_shape: block_shape.clone(),
                        offsets: updated,
                    }
                }
                (Some(other), _) => other.clone(),
                (None, _) => SymVal::NonAffine {
                    base_hint: None,
                    reason: "loop-carried value".into(),
                },
            };
            self.env.insert(c.block_arg, closed_form.clone());
            final_carry_vals.push(closed_form);
        }

        // Step C: Analyze body instructions with closed-form SCEV pointers.
        self.analyze_insts(body)?;
        self.region_results.insert(for_id, final_carry_vals);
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
                let spec = synthesize_block_spec(&base, &offset, role, span)?;
                self.insert_or_merge_spec(spec);
                Ok(())
            }
            Some(SymVal::BlockPtr {
                base,
                block_shape,
                offsets,
            }) => {
                let spec =
                    synthesize_block_spec_from_block_ptr(&base, &block_shape, &offsets, role, span);
                self.insert_or_merge_spec(spec);
                Ok(())
            }
            Some(SymVal::NonAffine { base_hint, reason }) => {
                if self.strict_mosaic {
                    return Err(Diagnostic::NonAffineAccess {
                        ptr_expr: format!("{ptr_id}"),
                        reason: format!(
                            "{reason}; TPU Mosaic DMA requires statically affine BlockSpec(block_shape, index_map)"
                        ),
                        span,
                    });
                }
                let base_name = base_hint.unwrap_or_else(|| "dynamic_ptr".to_string());
                self.tier_reasons.push(TierReason {
                    tier: LoweringTier::Tier2DynamicPallas,
                    construct: format!("indirect access on `{base_name}`"),
                    reason: format!(
                        "{reason}; downgrading `{base_name}` to Tier 2 HBM ref (`pltpu.MemorySpace.HBM`)"
                    ),
                    span,
                });
                let spec = BlockSpec {
                    param_name: base_name,
                    role,
                    memory_space: MemorySpace::Hbm,
                    block_shape: vec![DimExpr::Const(128)],
                    index_map_exprs: vec!["0".to_string()],
                    grid_axes: Vec::new(),
                    dynamic_loop_axes: Vec::new(),
                    span,
                };
                self.insert_or_merge_spec(spec);
                Ok(())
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

    fn insert_or_merge_spec(&mut self, spec: BlockSpec) {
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
    }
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
            | Op::Reshape { value, .. } => eval_reshape(env.get(value), &inst.op),
            Op::MakeBlockPtr {
                base,
                offsets,
                block_shape,
                ..
            } => eval_make_block_ptr(env, *base, offsets, block_shape),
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
fn eval_reshape(val: Option<&SymVal>, op: &Op) -> SymVal {
    let non_affine = |val: Option<&SymVal>| SymVal::NonAffine {
        base_hint: base_of_sym(val),
        reason: "reshaped index is not a simple per-dimension range".into(),
    };
    let Some(val) = val else {
        return non_affine(None);
    };
    let remap = |expr: &AffineExpr| -> Option<AffineExpr> {
        let mut terms = BTreeMap::new();
        for (atom, coeff) in &expr.terms {
            let atom = match atom {
                AffineAtom::Arange { start, end, dim } => AffineAtom::Arange {
                    start: *start,
                    end: end.clone(),
                    dim: match op {
                        Op::ExpandDims { axis, .. } if axis <= dim => dim + 1,
                        // Only `[n] -> [1, .., n, .., 1]` keeps a range on one dimension.
                        Op::Reshape { shape, .. } => {
                            let mut wide = shape
                                .iter()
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
    block_shape: &[DimExpr],
) -> SymVal {
    let base_name = match env.get(&base) {
        Some(SymVal::Ptr { base, .. }) => base.clone(),
        _ => {
            return SymVal::NonAffine {
                base_hint: None,
                reason: "make_block_ptr base is not a device pointer".into(),
            }
        }
    };
    let mut off_exprs = Vec::with_capacity(offsets.len());
    for o in offsets {
        match env.get(o) {
            Some(SymVal::Affine(e)) => off_exprs.push(e.clone()),
            _ => off_exprs.push(AffineExpr::zero()),
        }
    }
    SymVal::BlockPtr {
        base: base_name,
        block_shape: block_shape.to_vec(),
        offsets: off_exprs,
    }
}

fn eval_advance(env: &HashMap<ValueId, SymVal>, ptr: ValueId, delta_ids: &[ValueId]) -> SymVal {
    let Some(SymVal::BlockPtr {
        base,
        block_shape,
        offsets,
    }) = env.get(&ptr)
    else {
        return SymVal::NonAffine {
            base_hint: base_of_sym(env.get(&ptr)),
            reason: "tl.advance target is not a block pointer".into(),
        };
    };

    let mut next_offsets = offsets.clone();
    for (off, delta_id) in next_offsets.iter_mut().zip(delta_ids.iter()) {
        if let Some(SymVal::Affine(d)) = env.get(delta_id) {
            *off = off.add(d);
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
) -> BlockSpec {
    let mut index_map_exprs = Vec::with_capacity(block_shape.len());
    let mut grid_axes = Vec::new();

    for (dim_idx, _) in block_shape.iter().enumerate() {
        if let Some(off) = offsets.get(dim_idx) {
            if let Some(axis) = off.terms.keys().find_map(|a| match a {
                AffineAtom::ProgramId(ax) => Some(*ax),
                _ => None,
            }) {
                grid_axes.push(axis);
                index_map_exprs.push(format!("pid_{axis}"));
            } else if off.terms.keys().any(|a| matches!(a, AffineAtom::LoopIv(_))) {
                index_map_exprs.push("__loop_iv__".to_string());
            } else {
                index_map_exprs.push("0".to_string());
            }
        } else {
            index_map_exprs.push("0".to_string());
        }
    }

    BlockSpec {
        param_name: base.to_string(),
        role,
        memory_space: MemorySpace::Vmem,
        block_shape: block_shape.to_vec(),
        index_map_exprs,
        grid_axes,
        dynamic_loop_axes: Vec::new(),
        span,
    }
}

fn synthesize_block_spec(
    base: &str,
    offset: &AffineExpr,
    role: RefRole,
    span: Span,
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
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    if arange_dims.windows(2).any(|w| w[0].2 > w[1].2) {
        return Err(Diagnostic::UnsupportedConstruct {
            construct: format!("transposed access on `{base}`"),
            reason: "Tile dimensions are ordered differently from the tensor's strides; load the tile untransposed and apply `tl.trans`".into(),
            span,
        });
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
        } else if let Some(pos) = loop_iv_terms
            .iter()
            .position(|(_, f)| f == stride_factors || f == &expected)
        {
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

    for (axis, _) in unmatched_pids.into_iter().rev() {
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
