pub mod codegen;
pub mod diagnostics;
pub mod frontend;
pub mod ir;
pub mod passes;
pub mod verify;

use clap::ValueEnum;

/// Supported Google Cloud TPU hardware targets and their static VMEM capacities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TpuTarget {
    #[value(name = "tpu-v5e")]
    V5e,
    #[value(name = "tpu-v5p")]
    V5p,
    #[value(name = "tpu-v6e")]
    V6e,
}

impl TpuTarget {
    pub fn name(self) -> &'static str {
        match self {
            TpuTarget::V5e => "tpu-v5e",
            TpuTarget::V5p => "tpu-v5p",
            TpuTarget::V6e => "tpu-v6e",
        }
    }

    /// Per-core VMEM capacity in bytes (16 MiB for v5e, 32 MiB for v5p / v6e).
    pub fn vmem_bytes(self) -> usize {
        match self {
            TpuTarget::V5e => 16 * 1024 * 1024,
            TpuTarget::V5p | TpuTarget::V6e => 32 * 1024 * 1024,
        }
    }
}
