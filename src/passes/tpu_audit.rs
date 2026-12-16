use crate::diagnostics::Diagnostic;
use crate::ir::{DimExpr, Inst, IrType, Kernel, LoweringTier, Op, ParamKind, ValueId};
use crate::passes::affine_recovery::{AffineRecoveryResult, MemorySpace, RefRole};
use crate::TpuTarget;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimSemantics {
    Parallel,
    Arbitrary,
}

impl DimSemantics {
    pub fn as_str(self) -> &'static str {
        match self {
            DimSemantics::Parallel => "parallel",
            DimSemantics::Arbitrary => "arbitrary",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TpuAuditReport {
    pub target: TpuTarget,
    pub tier: LoweringTier,
    pub dimension_semantics: Vec<DimSemantics>,
    pub peak_vmem_bytes: usize,
    pub vmem_limit_bytes: usize,
    pub vmem_utilization_pct: f64,
    pub warnings: Vec<Diagnostic>,
}

const DEFAULT_SYMBOLIC_BLOCK: usize = 128;
const DOUBLE_BUFFER_FACTOR: usize = 2;

pub fn audit_tpu_constraints(
    kernel: &Kernel,
    recovery: &AffineRecoveryResult,
    target: TpuTarget,
    constexpr_overrides: &HashMap<String, usize>,
) -> Result<TpuAuditReport, Diagnostic> {
    let mut const_dims: HashMap<String, usize> = HashMap::new();
    for p in &kernel.params {
        if let ParamKind::Constexpr { default: Some(v) } = p.kind {
            if v > 0 {
                const_dims.insert(p.name.clone(), v as usize);
            }
        }
    }
    for (k, v) in constexpr_overrides {
        const_dims.insert(k.clone(), *v);
    }

    // 1. Determine overall 3-Tier lowering classification from recovery findings.
    let mut tier = LoweringTier::Tier1NativeMosaic;
    let mut warnings = Vec::new();
    for tr in &recovery.tier_reasons {
        if tr.tier > tier {
            tier = tr.tier;
        }
        warnings.push(Diagnostic::TierDowngradeWarning {
            tier: tr.tier.label().to_string(),
            construct: tr.construct.clone(),
            reason: tr.reason.clone(),
            span: tr.span,
        });
    }

    // 2. Infer `dimension_semantics` ("parallel" vs "arbitrary") per TPU grid axis.
    let mut dimension_semantics = vec![DimSemantics::Parallel; recovery.grid_rank];
    for spec in &recovery.specs {
        if matches!(spec.role, RefRole::InOut) {
            dimension_semantics.fill(DimSemantics::Arbitrary);
        } else if matches!(spec.role, RefRole::Output) {
            for (axis, sem) in dimension_semantics.iter_mut().enumerate() {
                if !spec.grid_axes.contains(&(axis as u8)) {
                    *sem = DimSemantics::Arbitrary;
                }
            }
        }
    }

    // 3. Audit TPU 8x128 tile geometry for VMEM-resident BlockSpecs.
    for spec in &recovery.specs {
        if spec.memory_space == MemorySpace::Hbm {
            continue;
        }
        let rank = spec.block_shape.len();
        for (idx, dim) in spec.block_shape.iter().enumerate() {
            let size = resolve_dim(dim, &const_dims);
            let align = if idx == rank - 1 {
                128
            } else if rank >= 2 && idx == rank - 2 {
                8
            } else {
                continue;
            };
            let padded = size.div_ceil(align) * align;
            let waste_pct = ((padded - size) as f64 / padded as f64) * 100.0;
            if waste_pct > 25.0 {
                warnings.push(Diagnostic::AlignmentWarning {
                    dim_name: format!("{}[dim {idx}] ({dim})", spec.param_name),
                    dim_size: size,
                    waste_pct,
                    span: spec.span,
                });
            }
        }
    }

    // 4. Static SSA live-range VMEM budget estimation (double-buffered DMA + live tiles).
    let mut live_tile_bytes: usize = 0;
    for spec in &recovery.specs {
        if spec.memory_space == MemorySpace::Hbm && !spec.needs_vmem_copy() {
            continue;
        }
        let elems: usize = spec
            .block_shape
            .iter()
            .map(|d| resolve_dim(d, &const_dims))
            .product();
        live_tile_bytes = live_tile_bytes.saturating_add(elems.saturating_mul(4));
    }
    live_tile_bytes =
        live_tile_bytes.saturating_add(compute_peak_live_tile_bytes(&kernel.body, &const_dims));

    let peak_vmem_bytes = live_tile_bytes.saturating_mul(DOUBLE_BUFFER_FACTOR);
    let vmem_limit_bytes = target.vmem_bytes();
    let vmem_utilization_pct = (peak_vmem_bytes as f64 / vmem_limit_bytes as f64) * 100.0;

    if peak_vmem_bytes > vmem_limit_bytes {
        return Err(Diagnostic::VmemExceeded {
            used_bytes: peak_vmem_bytes,
            limit_bytes: vmem_limit_bytes,
            target: target.name().to_string(),
            span: kernel.span,
        });
    }

    Ok(TpuAuditReport {
        target,
        tier,
        dimension_semantics,
        peak_vmem_bytes,
        vmem_limit_bytes,
        vmem_utilization_pct,
        warnings,
    })
}

fn resolve_dim(dim: &DimExpr, const_dims: &HashMap<String, usize>) -> usize {
    match dim {
        DimExpr::Const(n) => *n,
        DimExpr::Param(name) => *const_dims.get(name).unwrap_or(&DEFAULT_SYMBOLIC_BLOCK),
    }
}

fn compute_peak_live_tile_bytes(insts: &[Inst], const_dims: &HashMap<String, usize>) -> usize {
    let mut flat: Vec<&Inst> = Vec::new();
    flatten_insts(insts, &mut flat);

    let mut def_pos: HashMap<ValueId, (usize, usize)> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();

    for (idx, inst) in flat.iter().enumerate() {
        if let IrType::Tile { elem, shape } = &inst.ty {
            let elems: usize = shape.iter().map(|d| resolve_dim(d, const_dims)).product();
            let bytes = elems.saturating_mul(elem.byte_width());
            def_pos.insert(inst.id, (idx, bytes));
            last_use.insert(inst.id, idx);
        }
        for used in op_operands(&inst.op) {
            if let Some(end) = last_use.get_mut(&used) {
                *end = (*end).max(idx);
            }
        }
    }

    let mut peak: usize = 0;
    for pt in 0..flat.len() {
        let mut live_at_pt: usize = 0;
        for (vid, &(start, bytes)) in &def_pos {
            let end = last_use.get(vid).copied().unwrap_or(start);
            if pt >= start && pt <= end {
                live_at_pt = live_at_pt.saturating_add(bytes);
            }
        }
        peak = peak.max(live_at_pt);
    }
    peak
}

fn flatten_insts<'a>(insts: &'a [Inst], out: &mut Vec<&'a Inst>) {
    for inst in insts {
        out.push(inst);
        match &inst.op {
            Op::For { body, .. } => flatten_insts(body, out),
            Op::If {
                then_body,
                else_body,
                ..
            } => {
                flatten_insts(then_body, out);
                flatten_insts(else_body, out);
            }
            Op::While {
                cond_body, body, ..
            } => {
                flatten_insts(cond_body, out);
                flatten_insts(body, out);
            }
            _ => {}
        }
    }
}

fn op_operands(op: &Op) -> Vec<ValueId> {
    match op {
        Op::Load { ptr, mask, other } => {
            let mut v = vec![*ptr];
            if let Some(m) = mask {
                v.push(*m);
            }
            if let Some(o) = other {
                v.push(*o);
            }
            v
        }
        Op::Store { ptr, value, mask }
        | Op::Atomic {
            ptr, value, mask, ..
        } => {
            let mut v = vec![*ptr, *value];
            if let Some(m) = mask {
                v.push(*m);
            }
            v
        }
        Op::MakeBlockPtr {
            base,
            shape,
            strides,
            offsets,
            ..
        } => {
            let mut v = vec![*base];
            v.extend(shape);
            v.extend(strides);
            v.extend(offsets);
            v
        }
        Op::Advance { ptr, offsets } => {
            let mut v = vec![*ptr];
            v.extend(offsets);
            v
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Div(a, b)
        | Op::FloorDiv(a, b)
        | Op::Mod(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::Maximum(a, b)
        | Op::Minimum(a, b)
        | Op::Join { lhs: a, rhs: b }
        | Op::Interleave { lhs: a, rhs: b }
        | Op::Cmp { lhs: a, rhs: b, .. } => vec![*a, *b],
        Op::Neg(v)
        | Op::Not(v)
        | Op::Abs(v)
        | Op::Exp(v)
        | Op::Exp2(v)
        | Op::Log(v)
        | Op::Log2(v)
        | Op::Rsqrt(v)
        | Op::Sqrt(v)
        | Op::Sigmoid(v)
        | Op::Tanh(v)
        | Op::Cos(v)
        | Op::Sin(v)
        | Op::Floor(v)
        | Op::Ceil(v)
        | Op::Cast { value: v, .. }
        | Op::Sum { value: v, .. }
        | Op::Max { value: v, .. }
        | Op::Min { value: v, .. }
        | Op::ArgMax { value: v, .. }
        | Op::ArgMin { value: v, .. }
        | Op::CumSum { value: v, .. }
        | Op::ExpandDims { value: v, .. }
        | Op::BroadcastTo { value: v, .. }
        | Op::Reshape { value: v, .. }
        | Op::Trans { value: v }
        | Op::Permute { value: v, .. }
        | Op::Split { value: v }
        | Op::Full { value: v, .. } => vec![*v],
        Op::Where { cond, x, y } => vec![*cond, *x, *y],
        Op::Dot { lhs, rhs, acc } => {
            let mut v = vec![*lhs, *rhs];
            if let Some(a) = acc {
                v.push(*a);
            }
            v
        }
        Op::For {
            start,
            end,
            step,
            carries,
            yielded,
            ..
        } => {
            let mut v = vec![*start, *end, *step];
            v.extend(carries.iter().map(|c| c.init));
            v.extend(yielded);
            v
        }
        Op::If {
            cond,
            then_yield,
            else_yield,
            ..
        } => {
            let mut v = vec![*cond];
            v.extend(then_yield);
            v.extend(else_yield);
            v
        }
        Op::While {
            carries,
            cond_val,
            yielded,
            ..
        } => {
            let mut v = vec![*cond_val];
            v.extend(carries.iter().map(|c| c.init));
            v.extend(yielded);
            v
        }
        Op::ExtractCarry { source, .. } | Op::ExtractTuple { source, .. } => vec![*source],
        _ => vec![],
    }
}
