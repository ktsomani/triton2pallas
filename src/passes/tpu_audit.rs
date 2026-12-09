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
        if spec.memory_space == MemorySpace::Hbm {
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
        Op::ExtractCarry { source, .. } => vec![*source],
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse_triton_module;
    use crate::passes::affine_recovery::{recover_block_specs, recover_block_specs_with_mode};

    #[test]
    fn recovers_scev_pointer_advancing_matmul_as_tier1_3d_grid() {
        let src = r#"
@triton.jit
def scev_matmul(a_ptr, b_ptr, c_ptr, K, N, BLOCK_M: tl.constexpr = 128, BLOCK_K: tl.constexpr = 128, BLOCK_N: tl.constexpr = 128):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)
"#;
        let module = parse_triton_module(src, "scev_matmul.py").unwrap();
        let recovery = recover_block_specs(&module.kernels[0]).unwrap();
        assert_eq!(recovery.grid_rank, 3);
        assert_eq!(recovery.reduction_axis, Some(2));
        assert_eq!(recovery.specs[0].index_map_exprs, vec!["pid_0", "pid_2"]);
        assert_eq!(recovery.specs[1].index_map_exprs, vec!["pid_2", "pid_1"]);
        assert_eq!(recovery.specs[2].index_map_exprs, vec!["pid_0", "pid_1"]);

        let audit = audit_tpu_constraints(
            &module.kernels[0],
            &recovery,
            TpuTarget::V6e,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(audit.tier, LoweringTier::Tier1NativeMosaic);
        assert_eq!(
            audit.dimension_semantics,
            vec![
                DimSemantics::Parallel,
                DimSemantics::Parallel,
                DimSemantics::Arbitrary
            ]
        );
    }

    #[test]
    fn recovers_make_block_ptr_and_advance_as_tier1() {
        let src = r#"
@triton.jit
def block_ptr_matmul(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_M: tl.constexpr = 128, BLOCK_K: tl.constexpr = 128, BLOCK_N: tl.constexpr = 128):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_bp = tl.make_block_ptr(base=a_ptr, shape=(M, K), strides=(stride_am, stride_ak), offsets=(pid_m * BLOCK_M, 0), block_shape=(BLOCK_M, BLOCK_K))
    b_bp = tl.make_block_ptr(base=b_ptr, shape=(K, N), strides=(stride_bk, stride_bn), offsets=(0, pid_n * BLOCK_N), block_shape=(BLOCK_K, BLOCK_N))
    c_bp = tl.make_block_ptr(base=c_ptr, shape=(M, N), strides=(stride_cm, stride_cn), offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N), block_shape=(BLOCK_M, BLOCK_N))
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_bp)
        b = tl.load(b_bp)
        acc += tl.dot(a, b)
        a_bp = tl.advance(a_bp, (0, BLOCK_K))
        b_bp = tl.advance(b_bp, (BLOCK_K, 0))
    tl.store(c_bp, acc)
"#;
        let module = parse_triton_module(src, "bp_matmul.py").unwrap();
        let recovery = recover_block_specs(&module.kernels[0]).unwrap();
        assert_eq!(recovery.grid_rank, 3);
        assert_eq!(recovery.specs[0].index_map_exprs, vec!["pid_0", "pid_2"]);
        assert_eq!(recovery.specs[1].index_map_exprs, vec!["pid_2", "pid_1"]);
        assert_eq!(recovery.specs[2].index_map_exprs, vec!["pid_0", "pid_1"]);
    }

    #[test]
    fn recovers_mixed_rank_liger_style_rmsnorm() {
        let src = r#"
@triton.jit
def liger_rmsnorm(x_ptr, x_row_stride, y_ptr, y_row_stride, w_ptr, eps, BLOCK_SIZE: tl.constexpr = 128):
    row = tl.program_id(0)
    x_row = x_ptr + row * x_row_stride
    y_row = y_ptr + row * y_row_stride
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_row + cols)
    w = tl.load(w_ptr + cols)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / BLOCK_SIZE + eps)
    tl.store(y_row + cols, x * inv * w)
"#;
        let module = parse_triton_module(src, "liger_rms.py").unwrap();
        let recovery = recover_block_specs(&module.kernels[0]).unwrap();
        assert_eq!(recovery.specs[0].block_shape.len(), 2); // 2D (1, BLOCK_SIZE)
        assert_eq!(recovery.specs[0].index_map_exprs, vec!["pid_0", "0"]);
        assert_eq!(recovery.specs[2].block_shape.len(), 1); // 1D (BLOCK_SIZE,) weight
        assert_eq!(recovery.specs[2].index_map_exprs, vec!["0"]);
    }

    #[test]
    fn classifies_indirect_gather_tier2_and_strict_rejects() {
        let src = r#"
@triton.jit
def indirect_gather(x_ptr, idx_ptr, out_ptr, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    idx = tl.load(idx_ptr + offs)
    vals = tl.load(x_ptr + idx)
    tl.store(out_ptr + offs, vals)
"#;
        let module = parse_triton_module(src, "gather.py").unwrap();

        // Default 3-tier mode: downgrades x_ptr to Tier 2 HBM ref.
        let rec = recover_block_specs(&module.kernels[0]).unwrap();
        let audit =
            audit_tpu_constraints(&module.kernels[0], &rec, TpuTarget::V6e, &HashMap::new())
                .unwrap();
        assert_eq!(audit.tier, LoweringTier::Tier2DynamicPallas);

        // Strict Mosaic mode: hard-rejects with NonAffineAccess.
        let err = recover_block_specs_with_mode(&module.kernels[0], true)
            .expect_err("strict mode must reject indirect gather");
        assert!(matches!(err, Diagnostic::NonAffineAccess { .. }));
    }

    #[test]
    fn classifies_atomic_add_as_tier3_xla_fallback() {
        let src = r#"
@triton.jit
def atomic_hist(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    tl.atomic_add(out_ptr + offs, x)
"#;
        let module = parse_triton_module(src, "atomic.py").unwrap();
        let rec = recover_block_specs(&module.kernels[0]).unwrap();
        let audit =
            audit_tpu_constraints(&module.kernels[0], &rec, TpuTarget::V6e, &HashMap::new())
                .unwrap();
        assert_eq!(audit.tier, LoweringTier::Tier3XlaFallback);
        assert_eq!(audit.dimension_semantics, vec![DimSemantics::Arbitrary]);
    }

    #[test]
    fn rejects_vmem_overflow_on_tpu_v5e() {
        let src = r#"
@triton.jit
def huge_tile(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr = 2097152):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, x)
"#;
        let module = parse_triton_module(src, "huge_tile.py").unwrap();
        let recovery = recover_block_specs(&module.kernels[0]).unwrap();
        let err = audit_tpu_constraints(
            &module.kernels[0],
            &recovery,
            TpuTarget::V5e,
            &HashMap::new(),
        )
        .expect_err("must reject VMEM overflow");
        assert!(matches!(err, Diagnostic::VmemExceeded { .. }));
    }
}
