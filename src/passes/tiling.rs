//! Choose TPU-sized tiles.
//!
//! GPU kernels use small tiles (often 128 elements) because thousands of programs run at once. A
//! TPU runs programs one after another, so small tiles spend most of their time on overhead. This
//! pass makes each TPU program do the work of many GPU programs, without changing any result:
//!
//! * One-dimensional kernels and one-row-per-program kernels process many original tiles at once,
//!   one per row of an `(rows, BLOCK)` tile. Per-tile math such as a norm or softmax still sees
//!   exactly one original tile, because it runs along the last axis.
//! * Plain matmuls use larger blocks.
//!
//! The generated wrapper picks the final sizes from the input shapes.

use crate::codegen::pallas::compute_live_compute_ids;
use crate::diagnostics::{Diagnostic, Span};
use crate::ir::{DimExpr, Kernel, Op};
use crate::passes::affine_recovery::{AffineRecoveryResult, BlockSpec, MemorySpace, RefRole};

/// Sizes beyond these gave no measurable speedup on a TPU v5e.
const MAX_ROW_TILE_ELEMS: usize = 64 * 1024;
const MAX_MATMUL_SIDE: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tiling {
    /// Each program handles up to `max_elems / block` original tiles, stacked as rows.
    Rows {
        /// The arrays are one-dimensional and reshaped to `(tiles, block)` around the kernel.
        flat: bool,
        block: DimExpr,
        max_elems: usize,
    },
    /// Blocks of `c += a @ b` grow up to `max_side`.
    Matmul {
        /// The kernel's own `[M, K, N]` block sizes.
        blocks: [DimExpr; 3],
        max_side: usize,
    },
}

/// Names the generated wrapper gives the chosen sizes.
pub const ROWS: &str = "_rows";
pub const MATMUL_BLOCKS: [&str; 3] = ["_block_m", "_block_k", "_block_n"];

impl Tiling {
    /// Halve the tile so that it needs less VMEM. Returns false if it is already minimal.
    pub fn shrink(&mut self) -> bool {
        let (size, min) = match self {
            Tiling::Rows { max_elems, .. } => (max_elems, 1024),
            Tiling::Matmul { max_side, .. } => (max_side, 128),
        };
        let can_shrink = *size > min;
        if can_shrink {
            *size /= 2;
        }
        can_shrink
    }
}

impl AffineRecoveryResult {
    /// The `BlockSpec`s to generate, after applying `tiling`.
    pub fn tiled_specs(&self) -> Vec<BlockSpec> {
        let mut specs = self.specs.clone();
        let named = |n: &str| DimExpr::Param(n.to_string());
        match &self.tiling {
            Some(Tiling::Rows { flat, .. }) => {
                for s in specs.iter_mut().filter(|s| !s.grid_axes.is_empty()) {
                    if *flat {
                        s.block_shape.insert(0, named(ROWS));
                        s.index_map_exprs.push("0".to_string());
                    } else {
                        s.block_shape[0] = named(ROWS);
                    }
                }
            }
            Some(Tiling::Matmul { .. }) => {
                let [m, k, n] = MATMUL_BLOCKS.map(named);
                let shapes = [vec![m.clone(), k.clone()], vec![k, n.clone()], vec![m, n]];
                for (s, shape) in specs.iter_mut().zip(shapes) {
                    s.block_shape = shape;
                }
            }
            None => {}
        }
        specs
    }

    pub fn has_row_tiles(&self) -> bool {
        matches!(self.tiling, Some(Tiling::Rows { .. }))
    }
}

/// Select a tiling. Pallas rejects one-row tiles on TPU, so a kernel that has them but cannot be
/// widened without changing its meaning is an error; other kernels just keep their own tiles.
pub fn tile_for_tpu(
    kernel: &Kernel,
    recovery: &mut AffineRecoveryResult,
) -> Result<(), Diagnostic> {
    if recovery.reduction_axis.is_some() {
        recovery.tiling = matmul_tiling(recovery);
        return Ok(());
    }
    let Some(unit_row) = recovery.specs.iter().find(|s| s.is_unit_row()) else {
        if let Some(block) = flat_block(recovery) {
            if row_blocker(kernel).is_none() {
                recovery.tiling = Some(Tiling::Rows {
                    flat: true,
                    block,
                    max_elems: MAX_ROW_TILE_ELEMS,
                });
            }
        }
        return Ok(());
    };

    let blocker = if recovery.grid_rank != 1 {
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
        row_blocker(kernel)
    };
    if let Some((why, span)) = blocker {
        return Err(Diagnostic::UnsupportedConstruct {
            construct: format!("one-row tile on `{}`", unit_row.param_name),
            reason: format!(
                "Pallas rejects (1, N) tiles on TPU, and this kernel cannot process several rows at once because {why}"
            ),
            span,
        });
    }
    recovery.tiling = Some(Tiling::Rows {
        flat: false,
        block: unit_row.block_shape[1].clone(),
        max_elems: MAX_ROW_TILE_ELEMS,
    });
    Ok(())
}

/// Block size of a kernel whose position-dependent arrays are all 1D with the same tiling.
fn flat_block(recovery: &AffineRecoveryResult) -> Option<DimExpr> {
    let is_simple = |s: &BlockSpec| {
        s.memory_space == MemorySpace::Vmem && s.role != RefRole::InOut && s.block_shape.len() == 1
    };
    if recovery.grid_rank != 1 || !recovery.specs.iter().all(is_simple) {
        return None;
    }
    let mut tiled = recovery.specs.iter().filter(|s| !s.grid_axes.is_empty());
    let first = tiled.next()?;
    let block = first.block_shape[0].clone();
    let has_input = recovery
        .specs
        .iter()
        .any(|s| s.role == RefRole::Input && !s.grid_axes.is_empty());
    (has_input
        && block != DimExpr::Const(1)
        && first.index_map_exprs == ["pid_0"]
        && tiled.all(|s| s.block_shape[0] == block && s.index_map_exprs == ["pid_0"]))
    .then_some(block)
}

fn matmul_tiling(recovery: &AffineRecoveryResult) -> Option<Tiling> {
    let [a, b, c] = recovery.specs.as_slice() else {
        return None;
    };
    let maps = [["pid_0", "pid_2"], ["pid_2", "pid_1"], ["pid_0", "pid_1"]];
    let roles = [RefRole::Input, RefRole::Input, RefRole::Output];
    let canonical = [a, b, c]
        .iter()
        .zip(maps)
        .zip(roles)
        .all(|((s, map), role)| {
            s.index_map_exprs == map && s.role == role && s.block_shape.len() == 2
        });
    let blocks = [
        a.block_shape.first()?.clone(),
        a.block_shape.get(1)?.clone(),
        b.block_shape.get(1)?.clone(),
    ];
    let consistent =
        b.block_shape[0] == blocks[1] && c.block_shape == [blocks[0].clone(), blocks[2].clone()];
    (canonical && consistent).then_some(Tiling::Matmul {
        blocks,
        max_side: MAX_MATMUL_SIDE,
    })
}

/// First computation that would mean something different with one original tile per row.
fn row_blocker(kernel: &Kernel) -> Option<(String, Span)> {
    let live = compute_live_compute_ids(kernel);
    kernel
        .body
        .iter()
        .filter(|i| live.contains(&i.id))
        .find_map(|inst| match &inst.op {
            // Elementwise ops broadcast over the added row dimension. `program_id` becomes a
            // column holding each row's original program number.
            Op::Param(_)
            | Op::ProgramId { .. }
            | Op::ConstInt(_)
            | Op::ConstFloat(_)
            | Op::ConstBool(_)
            | Op::Arange { .. }
            | Op::Zeros { .. }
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
            | Op::Where { .. } => None,
            // Codegen moves these from axis 0 of the original tile to the last axis.
            Op::Sum { axis: Some(0), .. }
            | Op::Max { axis: Some(0), .. }
            | Op::Min { axis: Some(0), .. }
            | Op::CumSum { axis: 0, .. } => None,
            _ => Some(("this operation assumes a single row".to_string(), inst.span)),
        })
}
