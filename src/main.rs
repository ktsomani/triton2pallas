use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use triton2pallas::codegen::pallas::emit_pallas_module;
use triton2pallas::frontend::parse_triton_module;
use triton2pallas::passes::affine_recovery::{recover_block_specs, RefRole};
use triton2pallas::passes::tpu_audit::audit_tpu_constraints;
use triton2pallas::verify::emit_verify_harness;
use triton2pallas::TpuTarget;

#[derive(Parser, Debug)]
#[command(
    name = "triton2pallas",
    version,
    about = "Deterministic Triton-to-JAX/Pallas TPU Mosaic compiler"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Compile a Triton Python kernel to JAX/Pallas TPU Mosaic
    Compile {
        /// Input Python file containing `@triton.jit` kernel(s)
        input: PathBuf,

        /// Target TPU architecture
        #[arg(long, value_enum, default_value_t = TpuTarget::V6e)]
        target: TpuTarget,

        /// Output path for generated Pallas Python module
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// Emit a standalone CPU verification harness (`interpret=True`)
        #[arg(long, default_value_t = false)]
        verify: bool,

        /// Print lowered typed SSA TileIR to stdout
        #[arg(long, default_value_t = false)]
        dump_ir: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::Compile {
            input,
            target,
            out,
            verify,
            dump_ir,
        } => {
            let filename = input.to_string_lossy().to_string();
            let source = match fs::read_to_string(&input) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: failed to read `{filename}`: {e}");
                    return ExitCode::FAILURE;
                }
            };

            let module = match parse_triton_module(&source, &filename) {
                Ok(m) => m,
                Err(diag) => {
                    diag.eprint(&filename, &source);
                    return ExitCode::FAILURE;
                }
            };

            if dump_ir {
                print!("{module}");
            }

            for kernel in &module.kernels {
                let recovery = match recover_block_specs(kernel) {
                    Ok(r) => r,
                    Err(diag) => {
                        diag.eprint(&filename, &source);
                        return ExitCode::FAILURE;
                    }
                };

                let audit = match audit_tpu_constraints(kernel, &recovery, target, &HashMap::new())
                {
                    Ok(a) => a,
                    Err(diag) => {
                        diag.eprint(&filename, &source);
                        return ExitCode::FAILURE;
                    }
                };

                for w in &audit.warnings {
                    w.eprint(&filename, &source);
                }

                let mut py_code = emit_pallas_module(kernel, &recovery, &audit);
                if verify {
                    py_code.push_str(&emit_verify_harness(kernel, &recovery));
                }

                // Compact terminal compilation summary
                let sem: Vec<&str> = audit
                    .dimension_semantics
                    .iter()
                    .map(|s| s.as_str())
                    .collect();
                let vmem_kib = audit.peak_vmem_bytes as f64 / 1024.0;
                let limit_mib = audit.vmem_limit_bytes as f64 / (1024.0 * 1024.0);
                let align_status = if audit.warnings.is_empty() {
                    "OK (8x128 aligned)".to_string()
                } else {
                    format!("{} warning(s)", audit.warnings.len())
                };

                println!("=== triton2pallas :: {} [{}] ===", kernel.name, target.name());
                println!("  BlockSpecs ({}):", recovery.specs.len());
                for spec in &recovery.specs {
                    let role = match spec.role {
                        RefRole::Input => "IN ",
                        RefRole::Output => "OUT",
                        RefRole::InOut => "I/O",
                    };
                    let shape: Vec<String> = spec.block_shape.iter().map(|d| d.to_string()).collect();
                    println!(
                        "    [{role}] {:<14} shape=({})  index_map=({})",
                        spec.param_name,
                        shape.join(", "),
                        spec.index_map_exprs.join(", ")
                    );
                }
                println!("  Semantics : {:?}", sem);
                println!(
                    "  VMEM      : {:.1} KiB / {:.0} MiB ({:.2}%)",
                    vmem_kib, limit_mib, audit.vmem_utilization_pct
                );
                println!("  Alignment : {align_status}");
                println!(
                    "  Verify    : {}",
                    if verify { "enabled (interpret=True)" } else { "disabled" }
                );

                if let Some(ref out_path) = out {
                    if let Err(e) = fs::write(out_path, &py_code) {
                        eprintln!("error: failed to write `{}`: {e}", out_path.display());
                        return ExitCode::FAILURE;
                    }
                    println!("  Output    : {}", out_path.display());
                } else if !dump_ir {
                    println!("\n{py_code}");
                }
            }

            ExitCode::SUCCESS
        }
    }
}
