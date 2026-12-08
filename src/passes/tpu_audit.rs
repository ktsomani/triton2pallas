use crate::diagnostics::Diagnostic;
use crate::ir::{DimExpr, Inst, IrType, Kernel, Op, ParamKind, ValueId};
use crate::passes::affine_recovery::{AffineRecoveryResult, RefRole};
use crate::TpuTarget;
use std::collections::HashMap;

/// TPU Mosaic `dimension_semantics` per grid axis.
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

/// Complete TPU hardware audit report for a compiled kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct TpuAuditReport {
    pub target: TpuTarget,
    pub dimension_semantics: Vec<DimSemantics>,
    pub peak_vmem_bytes: usize,
    pub vmem_limit_bytes: usize,
    pub vmem_utilization_pct: f64,
    pub warnings: Vec<Diagnostic>,
}

/// Default symbolic tile dimension size when a `tl.constexpr` has no default value.
const DEFAULT_SYMBOLIC_BLOCK: usize = 128;
/// TPU Mosaic double-buffering factor for overlapping DMA transfers with MXU/VPU compute.
const DOUBLE_BUFFER_FACTOR: usize = 2;

/// Run TPU hardware constraints & VMEM audit on a kernel + its recovered `BlockSpec`s.
pub fn audit_tpu_constraints(
    kernel: &Kernel,
    recovery: &AffineRecoveryResult,
    target: TpuTarget,
    constexpr_overrides: &HashMap<String, usize>,
) -> Result<TpuAuditReport, Diagnostic> {
    // 1. Resolve `tl.constexpr` defaults + overrides.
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

    // 2. Infer `dimension_semantics`:
    // An axis is "arbitrary" if an output Ref is written without indexing by that axis
    // (indicating a cross-program reduction/overlap) or is read-modify-written (`InOut`).
    let mut dimension_semantics = vec![DimSemantics::Parallel; recovery.grid_rank];
    for spec in &recovery.specs {
        if matches!(spec.role, RefRole::InOut) {
            for sem in &mut dimension_semantics {
                *sem = DimSemantics::Arbitrary;
            }
        } else if matches!(spec.role, RefRole::Output) {
            for axis in 0..recovery.grid_rank {
                if !spec.grid_axes.contains(&(axis as u8)) {
                    dimension_semantics[axis] = DimSemantics::Arbitrary;
                }
            }
        }
    }

    // 3. Audit tile shapes against TPU 8x128 (sublane x lane) geometry.
    // Flag >25% padding waste on lane (last dim -> 128) or sublane (second-to-last dim -> 8).
    let mut warnings = Vec::new();
    for spec in &recovery.specs {
        let rank = spec.block_shape.len();
        for (idx, dim) in spec.block_shape.iter().enumerate() {
            let size = resolve_dim(dim, &const_dims);
            let align = if idx == rank - 1 {
                128 // lane dimension
            } else if rank >= 2 && idx == rank - 2 {
                8 // sublane dimension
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

    // 4. Static peak VMEM estimation:
    // Ref staging buffers + peak simultaneously live intermediate SSA tiles * 2x double-buffering.
    let mut live_tile_bytes: usize = 0;

    for spec in &recovery.specs {
        let elems: usize = spec
            .block_shape
            .iter()
            .map(|d| resolve_dim(d, &const_dims))
            .product();
        // Default 4 bytes (f32) for Ref staging buffers.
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

/// Flatten instructions in execution order and compute true peak simultaneously
/// live tile bytes across all SSA live ranges `[def_idx, last_use_idx]`.
fn compute_peak_live_tile_bytes(insts: &[Inst], const_dims: &HashMap<String, usize>) -> usize {
    let mut flat: Vec<&Inst> = Vec::new();
    flatten_insts(insts, &mut flat);

    // 1. Record definition index and tile byte size for every tile-typed SSA value.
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

    // 2. Sweep program points to find the maximum simultaneously live tile bytes.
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
        if let Op::For { body, .. } = &inst.op {
            flatten_insts(body, out);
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
        Op::Store { ptr, value, mask } => {
            let mut v = vec![*ptr, *value];
            if let Some(m) = mask {
                v.push(*m);
            }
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
        | Op::Cmp { lhs: a, rhs: b, .. } => vec![*a, *b],
        Op::Neg(v)
        | Op::Exp(v)
        | Op::Rsqrt(v)
        | Op::Sqrt(v)
        | Op::Sigmoid(v)
        | Op::Cos(v)
        | Op::Sin(v)
        | Op::Cast { value: v, .. }
        | Op::Sum { value: v, .. }
        | Op::Max { value: v, .. }
        | Op::ExpandDims { value: v, .. } => vec![*v],
        Op::Where { cond, x, y } => vec![*cond, *x, *y],
        Op::Dot { lhs, rhs, acc } => {
            let mut v = vec![*lhs, *rhs];
            if let Some(a) = acc {
                v.push(*a);
            }
            v
        }
        _ => vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse_triton_module;
    use crate::passes::affine_recovery::recover_block_specs;

    const VECTOR_ADD_SRC: &str = r#"
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr = 1024):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)
"#;

    #[test]
    fn recovers_block_specs_and_passes_tpu_audit_for_vector_add() {
        let module = parse_triton_module(VECTOR_ADD_SRC, "vector_add.py").unwrap();
        let kernel = &module.kernels[0];

        let recovery = recover_block_specs(kernel).expect("vector_add must be affine");
        assert_eq!(recovery.grid_rank, 1);
        assert_eq!(recovery.specs.len(), 3);
        assert_eq!(recovery.specs[0].param_name, "x_ptr");
        assert_eq!(recovery.specs[0].role, RefRole::Input);
        assert_eq!(recovery.specs[0].index_map_exprs, vec!["pid_0"]);
        assert_eq!(recovery.specs[2].param_name, "output_ptr");
        assert_eq!(recovery.specs[2].role, RefRole::Output);

        let audit = audit_tpu_constraints(kernel, &recovery, TpuTarget::V6e, &HashMap::new())
            .expect("vector_add fits comfortably in TPU v6e VMEM");
        assert_eq!(audit.dimension_semantics, vec![DimSemantics::Parallel]);
        assert!(audit.warnings.is_empty(), "1024 is 128-aligned: no padding warning");
        assert!(audit.peak_vmem_bytes > 0);
        assert!(audit.peak_vmem_bytes < TpuTarget::V6e.vmem_bytes());
    }

    #[test]
    fn emits_alignment_warning_when_padding_waste_exceeds_25_percent() {
        let src = r#"
@triton.jit
def unaligned_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr = 64):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + offs, x)
"#;
        let module = parse_triton_module(src, "unaligned.py").unwrap();
        let kernel = &module.kernels[0];
        let recovery = recover_block_specs(kernel).unwrap();
        let audit = audit_tpu_constraints(kernel, &recovery, TpuTarget::V5e, &HashMap::new()).unwrap();

        assert!(!audit.warnings.is_empty());
        assert!(matches!(
            audit.warnings[0],
            Diagnostic::AlignmentWarning { dim_size: 64, .. }
        ));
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
        let kernel = &module.kernels[0];
        let recovery = recover_block_specs(kernel).unwrap();
        let err = audit_tpu_constraints(kernel, &recovery, TpuTarget::V5e, &HashMap::new())
            .expect_err("must reject VMEM overflow on 16 MiB v5e");

        assert!(matches!(
            err,
            Diagnostic::VmemExceeded { target, .. } if target == "tpu-v5e"
        ));
    }

    #[test]
    fn rejects_indirect_gather_with_non_affine_diagnostic() {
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
        let err = recover_block_specs(&module.kernels[0])
            .expect_err("indirect gather must fail with NonAffineAccess");

        match err {
            Diagnostic::NonAffineAccess { reason, span, .. } => {
                assert!(reason.contains("tl.load"));
                assert!(span.end > span.start);
            }
            other => panic!("Expected NonAffineAccess, got {other:?}"),
        }
    }
}