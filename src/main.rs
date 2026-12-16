use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use triton2pallas::codegen::pallas::emit_pallas_module;
use triton2pallas::frontend::{is_ttir, parse_triton_module_with_consts, parse_ttir_module};
use triton2pallas::ir::{Kernel, Module};
use triton2pallas::passes::affine_recovery::recover_block_specs;
use triton2pallas::passes::gather_hoist::hoist_gathers;
use triton2pallas::passes::tiling::tile_for_tpu;
use triton2pallas::passes::tpu_audit::fit_and_audit;
use triton2pallas::verify::emit_verify_harness;
use triton2pallas::TpuTarget;

#[derive(Parser)]
#[command(
    name = "triton2pallas",
    version = "0.4.0",
    about = "Deterministic Triton-to-JAX/Pallas TPU Mosaic compiler with 3-tier lowering and static hardware verification"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Lower a @triton.jit kernel file or a TTIR dump into a runnable JAX/Pallas module.
    Compile {
        /// Path to the Triton Python source file, or a textual TTIR dump.
        input: PathBuf,
        /// Target Cloud TPU generation for VMEM & alignment checks.
        #[arg(long, value_enum, default_value_t = TpuTarget::V6e)]
        target: TpuTarget,
        /// Reject indirect gathers instead of running the lookup in JAX before the kernel.
        #[arg(long)]
        strict_mosaic: bool,
        /// No longer needed: kernels always use TPU-sized tiles where that is safe.
        #[arg(long, hide = true)]
        retile: bool,
        /// Override tl.constexpr values (repeatable, e.g. --const IS_CAUSAL=1 --const BLOCK_SIZE=128).
        #[arg(long = "const", value_parser = parse_const_kv)]
        consts: Vec<(String, i64)>,
        /// Comma-separated kernel argument names, for TTIR that prints them as %arg0, %arg1, ...
        #[arg(long, value_delimiter = ',')]
        arg_names: Vec<String>,
        /// Append an IR-driven CPU verification harness (interpret=True).
        #[arg(long)]
        verify: bool,
        /// Output Python file path (prints to stdout if omitted).
        #[arg(short, long)]
        out: Option<PathBuf>,
    },
    /// Run affine/SCEV BlockSpec recovery and TPU hardware audit without emitting code.
    Audit {
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = TpuTarget::V6e)]
        target: TpuTarget,
        #[arg(long)]
        strict_mosaic: bool,
        #[arg(long, hide = true)]
        retile: bool,
        #[arg(long = "const", value_parser = parse_const_kv)]
        consts: Vec<(String, i64)>,
        /// Comma-separated kernel argument names, for TTIR that prints them as %arg0, %arg1, ...
        #[arg(long, value_delimiter = ',')]
        arg_names: Vec<String>,
    },
    /// Dump the typed SSA TileIR after tl.constexpr partial evaluation.
    Ir {
        input: PathBuf,
        #[arg(long = "const", value_parser = parse_const_kv)]
        consts: Vec<(String, i64)>,
        /// Comma-separated kernel argument names, for TTIR that prints them as %arg0, %arg1, ...
        #[arg(long, value_delimiter = ',')]
        arg_names: Vec<String>,
    },
}

fn parse_const_kv(s: &str) -> Result<(String, i64), String> {
    let (k, v) = s
        .split_once('=')
        .ok_or_else(|| format!("Expected KEY=VALUE, got `{s}`"))?;
    let parsed = v
        .parse::<i64>()
        .map_err(|_| format!("Invalid integer value `{v}` for constexpr `{k}`"))?;
    Ok((k.trim().to_string(), parsed))
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Compile {
            input,
            target,
            strict_mosaic,
            retile: _,
            consts,
            arg_names,
            verify,
            out,
        } => {
            let (filename, source) = read_source(&input);
            let const_i64: HashMap<String, i64> = consts.into_iter().collect();
            let const_usize: HashMap<String, usize> = const_i64
                .iter()
                .filter(|(_, &v)| v > 0)
                .map(|(k, &v)| (k.clone(), v as usize))
                .collect();

            let module = load_module(&source, &filename, &const_i64, &arg_names);

            let mut full_py = String::new();
            for kernel in &hoist_unless_strict(module, strict_mosaic) {
                let mut recovery = match recover_block_specs(kernel) {
                    Ok(r) => r,
                    Err(d) => {
                        d.eprint(&filename, &source);
                        std::process::exit(1);
                    }
                };
                if let Err(d) = tile_for_tpu(kernel, &mut recovery) {
                    d.eprint(&filename, &source);
                    std::process::exit(1);
                }
                let audit = match fit_and_audit(kernel, &mut recovery, target, &const_usize) {
                    Ok(a) => a,
                    Err(d) => {
                        d.eprint(&filename, &source);
                        std::process::exit(1);
                    }
                };
                for w in &audit.warnings {
                    w.eprint(&filename, &source);
                }

                let sem: Vec<&str> = audit
                    .dimension_semantics
                    .iter()
                    .map(|s| s.as_str())
                    .collect();
                eprintln!(
                    "[triton2pallas] {} | {} | {} | VMEM {:.2}% ({} / {} B) | grid_rank={} ({})",
                    kernel.name,
                    audit.target.name(),
                    audit.tier.label(),
                    audit.vmem_utilization_pct,
                    audit.peak_vmem_bytes,
                    audit.vmem_limit_bytes,
                    recovery.grid_rank,
                    sem.join(", ")
                );

                full_py.push_str(&emit_pallas_module(kernel, &recovery, &audit));
                if verify {
                    full_py.push_str(&emit_verify_harness(kernel, &recovery));
                }
                full_py.push('\n');
            }

            if let Some(out_path) = out {
                if let Err(e) = fs::write(&out_path, &full_py) {
                    eprintln!("Failed to write {}: {e}", out_path.display());
                    std::process::exit(1);
                }
            } else {
                print!("{full_py}");
            }
        }
        Commands::Audit {
            input,
            target,
            strict_mosaic,
            retile: _,
            consts,
            arg_names,
        } => {
            let (filename, source) = read_source(&input);
            let const_i64: HashMap<String, i64> = consts.into_iter().collect();
            let const_usize: HashMap<String, usize> = const_i64
                .iter()
                .filter(|(_, &v)| v > 0)
                .map(|(k, &v)| (k.clone(), v as usize))
                .collect();

            let module = load_module(&source, &filename, &const_i64, &arg_names);

            for kernel in &hoist_unless_strict(module, strict_mosaic) {
                let mut recovery = match recover_block_specs(kernel) {
                    Ok(r) => r,
                    Err(d) => {
                        d.eprint(&filename, &source);
                        std::process::exit(1);
                    }
                };
                if let Err(d) = tile_for_tpu(kernel, &mut recovery) {
                    d.eprint(&filename, &source);
                    std::process::exit(1);
                }
                let audit = match fit_and_audit(kernel, &mut recovery, target, &const_usize) {
                    Ok(a) => a,
                    Err(d) => {
                        d.eprint(&filename, &source);
                        std::process::exit(1);
                    }
                };
                for w in &audit.warnings {
                    w.eprint(&filename, &source);
                }

                println!("Kernel: {}", kernel.name);
                println!("  Target:     {}", audit.target.name());
                println!("  Tier:       {}", audit.tier.label());
                println!("  Grid Rank:  {}", recovery.grid_rank);
                println!(
                    "  Semantics:  {:?}",
                    audit
                        .dimension_semantics
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                );
                println!(
                    "  VMEM Peak:  {} B / {} B ({:.2}%)",
                    audit.peak_vmem_bytes, audit.vmem_limit_bytes, audit.vmem_utilization_pct
                );
                for spec in &recovery.tiled_specs() {
                    println!(
                        "  BlockSpec:  {} ({:?}, {:?}) shape={:?} idx={:?}",
                        spec.param_name,
                        spec.role,
                        spec.memory_space,
                        spec.block_shape,
                        spec.index_map_exprs
                    );
                }
            }
        }
        Commands::Ir {
            input,
            consts,
            arg_names,
        } => {
            let (filename, source) = read_source(&input);
            let const_i64: HashMap<String, i64> = consts.into_iter().collect();
            let module = load_module(&source, &filename, &const_i64, &arg_names);
            print!("{module}");
        }
    }
}

/// Move indirect gathers ahead of the kernel, unless `--strict-mosaic` asks to reject them.
fn hoist_unless_strict(module: Module, strict_mosaic: bool) -> Vec<Kernel> {
    if strict_mosaic {
        return module.kernels;
    }
    module.kernels.iter().map(hoist_gathers).collect()
}

/// Parse Python or TTIR (detected from the content), exiting with a diagnostic on failure.
fn load_module(
    source: &str,
    filename: &str,
    consts: &HashMap<String, i64>,
    arg_names: &[String],
) -> Module {
    let ttir = is_ttir(source);
    if ttir && !consts.is_empty() {
        eprintln!("--const does not apply to TTIR: tl.constexpr values are already baked in. Re-dump the kernel with the values you want.");
        std::process::exit(1);
    }
    if !ttir && !arg_names.is_empty() {
        eprintln!("--arg-names only applies to TTIR input");
        std::process::exit(1);
    }
    let parsed = if ttir {
        parse_ttir_module(source, arg_names)
    } else {
        parse_triton_module_with_consts(source, filename, consts)
    };
    parsed.unwrap_or_else(|d| {
        d.eprint(filename, source);
        std::process::exit(1);
    })
}

fn read_source(path: &PathBuf) -> (String, String) {
    let filename = path.display().to_string();
    match fs::read_to_string(path) {
        Ok(s) => (filename, s),
        Err(e) => {
            eprintln!("Failed to read {filename}: {e}");
            std::process::exit(1);
        }
    }
}
