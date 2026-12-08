use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{
    AffineAtom, AffineCoeff, AffineExpr, DimExpr, Inst, Kernel, Op, ParamKind, ValueId,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Whether a recovered `BlockSpec` corresponds to an input or output `Ref`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefRole {
    Input,
    Output,
    InOut,
}

/// A synthesized Pallas `BlockSpec(block_shape, index_map)` for a kernel pointer parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpec {
    pub param_name: String,
    pub role: RefRole,
    pub block_shape: Vec<DimExpr>,
    /// Index-map expressions per tile dimension, e.g. `["pid_0"]` or `["pid_0", "pid_2"]`.
    pub index_map_exprs: Vec<String>,
    /// Grid axes referenced by this pointer's `index_map`.
    pub grid_axes: Vec<u8>,
    pub span: Span,
}

/// Full result of the affine recovery pass for a single kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineRecoveryResult {
    pub specs: Vec<BlockSpec>,
    pub grid_rank: usize,
    pub reduction_axis: Option<u8>,
}

/// Symbolic value tracked during pointer-expression analysis.
#[derive(Debug, Clone)]
enum SymVal {
    /// A known device pointer parameter plus an affine offset.
    Ptr { base: String, offset: AffineExpr },
    /// A pure affine integer/index expression.
    Affine(AffineExpr),
    /// A non-affine value (e.g., result of `tl.load`, `pid * pid`, float math).
    NonAffine { reason: String },
}

impl AffineExpr {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
            const_offset: 0,
        }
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

    /// Multiply an affine expression by a scalar constant or a single symbolic stride.
    /// Multiplying two grid/arange expressions (e.g. `pid * pid`) is non-affine and returns `None`.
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

/// Run the Pointer-to-`BlockSpec` affine recovery pass on a lowered `Kernel`.
pub fn recover_block_specs(kernel: &Kernel) -> Result<AffineRecoveryResult, Diagnostic> {
    let ptr_params: HashSet<&str> = kernel
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Pointer { .. }))
        .map(|p| p.name.as_str())
        .collect();

    let mut env: HashMap<ValueId, SymVal> = HashMap::new();
    let mut specs_by_param: BTreeMap<String, BlockSpec> = BTreeMap::new();
    let mut max_grid_axis: Option<u8> = None;
    let mut has_loop_iv = false;

    analyze_insts(
        &kernel.body,
        &ptr_params,
        &mut env,
        &mut specs_by_param,
        &mut max_grid_axis,
        &mut has_loop_iv,
    )?;

    let base_rank = max_grid_axis.map(|a| (a as usize) + 1).unwrap_or(1);
    let reduction_axis = if has_loop_iv {
        Some(base_rank as u8)
    } else {
        None
    };
    let grid_rank = if has_loop_iv { base_rank + 1 } else { base_rank };

    // Preserve kernel parameter order and bind lifted K-loop induction vars to `pid_k`.
    let mut ordered_specs = Vec::new();
    for p in &kernel.params {
        if let Some(mut spec) = specs_by_param.remove(&p.name) {
            if let Some(k_ax) = reduction_axis {
                for expr in &mut spec.index_map_exprs {
                    if expr == "__loop_iv__" {
                        *expr = format!("pid_{k_ax}");
                        spec.grid_axes.push(k_ax);
                    }
                }
            }
            ordered_specs.push(spec);
        }
    }

    Ok(AffineRecoveryResult {
        specs: ordered_specs,
        grid_rank,
        reduction_axis,
    })
}

fn analyze_insts(
    insts: &[Inst],
    ptr_params: &HashSet<&str>,
    env: &mut HashMap<ValueId, SymVal>,
    specs: &mut BTreeMap<String, BlockSpec>,
    max_grid_axis: &mut Option<u8>,
    has_loop_iv: &mut bool,
) -> Result<(), Diagnostic> {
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
                *max_grid_axis = Some(max_grid_axis.map_or(*axis, |m| m.max(*axis)));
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
                }))
            }
            Op::ExpandDims { value, .. } => env.get(value).cloned().unwrap_or(SymVal::NonAffine {
                reason: "expanded value is non-affine".into(),
            }),
            Op::Add(lhs, rhs) => eval_add(env.get(lhs), env.get(rhs)),
            Op::Sub(lhs, rhs) => eval_sub(env.get(lhs), env.get(rhs)),
            Op::Mul(lhs, rhs) => eval_mul(env.get(lhs), env.get(rhs)),
            Op::Neg(v) => match env.get(v) {
                Some(SymVal::Affine(e)) => SymVal::Affine(e.negate()),
                _ => SymVal::NonAffine {
                    reason: "negation of non-affine expression".into(),
                },
            },
            Op::Load { ptr, .. } => {
                record_access(*ptr, RefRole::Input, inst.span, env, specs)?;
                SymVal::NonAffine {
                    reason: "data-dependent value loaded from HBM (`tl.load`)".into(),
                }
            }
            Op::Store { ptr, .. } => {
                record_access(*ptr, RefRole::Output, inst.span, env, specs)?;
                SymVal::NonAffine {
                    reason: "store produces void".into(),
                }
            }
            Op::For {
                iv,
                iv_name,
                body,
                ..
            } => {
                *has_loop_iv = true;
                env.insert(
                    *iv,
                    SymVal::Affine(AffineExpr::atom(AffineAtom::LoopIv(iv_name.clone()))),
                );
                analyze_insts(body, ptr_params, env, specs, max_grid_axis, has_loop_iv)?;
                SymVal::NonAffine {
                    reason: "loop produces void".into(),
                }
            }
            _ => SymVal::NonAffine {
                reason: "non-affine arithmetic or math operation".into(),
            },
        };
        env.insert(inst.id, val);
    }
    Ok(())
}

fn eval_add(lhs: Option<&SymVal>, rhs: Option<&SymVal>) -> SymVal {
    match (lhs, rhs) {
        (Some(SymVal::Ptr { base, offset }), Some(SymVal::Affine(e)))
        | (Some(SymVal::Affine(e)), Some(SymVal::Ptr { base, offset })) => SymVal::Ptr {
            base: base.clone(),
            offset: offset.add(e),
        },
        (Some(SymVal::Affine(a)), Some(SymVal::Affine(b))) => SymVal::Affine(a.add(b)),
        (Some(SymVal::Ptr { base, .. }), Some(SymVal::NonAffine { reason }))
        | (Some(SymVal::NonAffine { reason }), Some(SymVal::Ptr { base, .. })) => {
            SymVal::NonAffine {
                reason: format!("pointer `{base}` offset depends on {reason}"),
            }
        }
        (Some(SymVal::NonAffine { reason }), _) | (_, Some(SymVal::NonAffine { reason })) => {
            SymVal::NonAffine {
                reason: reason.clone(),
            }
        }
        _ => SymVal::NonAffine {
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
        (Some(SymVal::NonAffine { reason }), _) | (_, Some(SymVal::NonAffine { reason })) => {
            SymVal::NonAffine {
                reason: reason.clone(),
            }
        }
        _ => SymVal::NonAffine {
            reason: "unsupported pointer subtraction".into(),
        },
    }
}

fn eval_mul(lhs: Option<&SymVal>, rhs: Option<&SymVal>) -> SymVal {
    match (lhs, rhs) {
        (Some(SymVal::Affine(a)), Some(SymVal::Affine(b))) => match a.mul(b) {
            Some(prod) => SymVal::Affine(prod),
            None => SymVal::NonAffine {
                reason: "non-linear multiplication of two index/grid terms".into(),
            },
        },
        (Some(SymVal::NonAffine { reason }), _) | (_, Some(SymVal::NonAffine { reason })) => {
            SymVal::NonAffine {
                reason: reason.clone(),
            }
        }
        _ => SymVal::NonAffine {
            reason: "cannot multiply a device pointer".into(),
        },
    }
}

fn record_access(
    ptr_id: ValueId,
    role: RefRole,
    span: Span,
    env: &HashMap<ValueId, SymVal>,
    specs: &mut BTreeMap<String, BlockSpec>,
) -> Result<(), Diagnostic> {
    match env.get(&ptr_id) {
        Some(SymVal::Ptr { base, offset }) => {
            let spec = synthesize_block_spec(base, offset, role, span);
            specs
                .entry(base.clone())
                .and_modify(|existing| {
                    if existing.role != role {
                        existing.role = RefRole::InOut;
                    }
                })
                .or_insert(spec);
            Ok(())
        }
        Some(SymVal::NonAffine { reason }) => Err(Diagnostic::NonAffineAccess {
            ptr_expr: format!("{ptr_id}"),
            reason: format!(
                "{reason}; TPU Mosaic DMA requires statically affine BlockSpec(block_shape, index_map)"
            ),
            span,
        }),
        _ => Err(Diagnostic::NonAffineAccess {
            ptr_expr: format!("{ptr_id}"),
            reason: "memory access does not resolve to a base pointer parameter + affine offset"
                .into(),
            span,
        }),
    }
}

fn coeff_factors(coeff: &AffineCoeff) -> Vec<String> {
    let mut factors = match coeff {
        AffineCoeff::Const(1) => vec![],
        AffineCoeff::Const(c) => vec![c.to_string()],
        AffineCoeff::Symbolic(syms) => syms.clone(),
    };
    factors.sort();
    factors
}

fn synthesize_block_spec(base: &str, offset: &AffineExpr, role: RefRole, span: Span) -> BlockSpec {
    let mut arange_dims: Vec<(String, Vec<String>)> = Vec::new();
    let mut pid_terms: Vec<(u8, Vec<String>)> = Vec::new();
    let mut loop_iv_terms: Vec<Vec<String>> = Vec::new();

    for (atom, coeff) in &offset.terms {
        match atom {
            AffineAtom::Arange { end, .. } => {
                arange_dims.push((end.clone(), coeff_factors(coeff)));
            }
            AffineAtom::ProgramId(axis) => {
                pid_terms.push((*axis, coeff_factors(coeff)));
            }
            AffineAtom::LoopIv(_) => {
                loop_iv_terms.push(coeff_factors(coeff));
            }
            _ => {}
        }
    }

    // Order dimensions outermost (largest/symbolic stride) -> innermost (stride 1).
    arange_dims.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

    let mut block_shape = Vec::new();
    let mut index_map_exprs = Vec::new();
    let mut grid_axes = Vec::new();

    for (end_str, stride_factors) in &arange_dims {
        let dim = end_str
            .parse::<usize>()
            .map(DimExpr::Const)
            .unwrap_or_else(|_| DimExpr::Param(end_str.clone()));
        block_shape.push(dim);

        let mut expected = stride_factors.clone();
        expected.push(end_str.clone());
        expected.sort();

        if let Some((axis, _)) = pid_terms.iter().find(|(_, f)| *f == expected) {
            grid_axes.push(*axis);
            index_map_exprs.push(format!("pid_{axis}"));
        } else if loop_iv_terms.iter().any(|f| f == stride_factors) {
            index_map_exprs.push("__loop_iv__".to_string());
        } else {
            index_map_exprs.push("0".to_string());
        }
    }

    if block_shape.is_empty() {
        block_shape.push(DimExpr::Const(1));
        index_map_exprs.push("0".to_string());
    }

    BlockSpec {
        param_name: base.to_string(),
        role,
        block_shape,
        index_map_exprs,
        grid_axes,
        span,
    }
}