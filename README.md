# triton2pallas

A deterministic Rust compiler and static TPU hardware verifier that lowers `@triton.jit` kernels into runnable **JAX/Pallas TPU Mosaic** modules.

Instead of blindly translating GPU code or relying on LLM guesswork, `triton2pallas` parses Python Triton kernels into a typed SSA IR (`TileIR`), recovers affine and loop-carried `BlockSpec`s, audits Cloud TPU VMEM and `8×128` vector register alignment before touching silicon, and emits verified `pl.pallas_call` modules.

## Architecture

```text
@triton.jit (.py)
   │
   ▼  rustpython-parser + tl.constexpr Partial Evaluation
Typed SSA TileIR (Structured For / If / While Regions)
   │
   ▼  Affine + SCEV Loop Pointer Recurrence Pass
BlockSpec Synthesis (Mixed-Rank, tl.make_block_ptr, tl.advance)
   │
   ▼  Static TPU Hardware Audit (v5e / v5p / v6e)
VMEM Live-Range Budget • 8×128 Alignment • 3-Tier Classification
   │
   ▼  JAX / Pallas Codegen + IR-Driven Verification Harness
Runnable pl.pallas_call (.py) + interpret=True Parity Check
```

### Three-Pillar Compiler Design
1. **`tl.constexpr` Partial Evaluation:** Evaluates compile-time constants and prunes dead `if CONSTEXPR:` branches (such as `IS_CAUSAL`, `CAST_F32`, or Gemma `OFFSET` flags) before IR emission so kernels stay in Tier 1 Native Mosaic.
2. **SCEV Loop Pointer Recurrence:** Tracks in-place pointer advancement across `for` loops (`a_ptrs += BLOCK_K`, `b_ptrs += BLOCK_K * N`, and `tl.make_block_ptr` / `tl.advance`) and lifts matmul K-loops into 3D Pallas grids with explicit `("parallel", "parallel", "arbitrary")` semantics.
3. **Structured SSA Regions:** Represents mutable loop accumulators and control flow via explicit SSA carry/yield bindings (`Op::For`, `Op::If`, `Op::While`), lowering cleanly into purely functional JAX primitives (`jax.lax.fori_loop`, `jax.lax.cond`, `jax.lax.while_loop`).

## 3-Tier Lowering Model

`triton2pallas` classifies every kernel by how cleanly its memory access patterns and control flow map to TPU hardware—and warns explicitly on any downgrade:

| Tier | Target Execution | Lowered Constructs |
| :--- | :--- | :--- |
| **Tier 1 — Native TPU Mosaic** | Static VMEM DMA (`BlockSpec`), MXU `jnp.dot`, VPU elementwise & reductions | Affine pointer math, mixed-rank inputs (2D + 1D), SCEV pointer loops, `tl.make_block_ptr`/`tl.advance`, folded `tl.constexpr` branches |
| **Tier 2 — Emulated Dynamic Pallas** | `pltpu.MemorySpace.HBM` refs + structured JAX control flow | Indirect gathers (`x_ptr + loaded_idx`), runtime `if`/`else` (`lax.cond`), data-dependent `while` (`lax.while_loop`) |
| **Tier 3 — XLA Fallback** | Serialized `arbitrary` grid updates | GPU-only atomics (`tl.atomic_add`, `atomic_max`, `atomic_min`, `atomic_xchg`) |
| **Hard Rejection** | Compile-time error (`E003` / `E201` / `E101`) | Raw NVIDIA PTX (`tl.inline_asm_elementwise`), VMEM budget overflow, or non-affine accesses under `--strict-mosaic` |

## Static Hardware Audit Example

GPU kernels like Liger-Kernel's RMSNorm assign **1 row per Triton program** (`row_idx = tl.program_id(0)`). On a TPU's `8×128` vector register unit (VPU), a `(1, 128)` tile leaves 7 of 8 sublanes empty. `triton2pallas` catches that geometry mismatch at compile time with source spans:

```text
[W202] Warning: TPU 8x128 alignment warning on `x_ptr[dim 0] (1)` (size 1): 87.5% padding waste
    ╭─[examples/11_liger_rmsnorm_constexpr.py:22:9]
    │
 22 │     x = tl.load(x_row_ptr + col_offsets)
    │         ────────────────┬───────────────
    │                         ╰───────────────── TPU 8x128 alignment warning on `x_ptr[dim 0] (1)` (size 1): 87.5% padding waste
────╯
[triton2pallas] liger_rmsnorm_kernel | tpu-v6e | Tier 1 (Native TPU Mosaic) | VMEM 0.02% (7168 / 33554432 B) | grid_rank=1 (parallel)
[liger_rmsnorm_kernel] PASS | max_abs_err=0.000e+00
```

## Quickstart

### Build & Test
```bash
cargo build --release
cargo test --all-targets
```

### CLI Commands

```bash
# Audit BlockSpecs, lowering tier, VMEM usage, and 8x128 alignment
triton2pallas audit examples/09_scev_pointer_matmul.py --target tpu-v6e

# Compile to JAX/Pallas and append a CPU interpret=True verification harness
triton2pallas compile examples/11_liger_rmsnorm_constexpr.py \
  --target tpu-v6e --const OFFSET=1 --verify -o liger_gemma.py
python liger_gemma.py

# Enforce strict Tier 1 Mosaic (hard-reject indirect gathers instead of downgrading to HBM)
triton2pallas audit kernel.py --target tpu-v5e --strict-mosaic

# Inspect the typed SSA TileIR after constexpr folding
triton2pallas ir examples/11_liger_rmsnorm_constexpr.py --const OFFSET=1
```

## Reference Kernel Suite

All 11 kernels in `examples/` are audited, lowered, and numerically verified in CI on every push:

| Kernel | Key Pattern Tested | Tier & Grid | Verification (`interpret=True`) |
| :--- | :--- | :--- | :--- |
| `01_vector_add.py` | 1D affine load/store + boundary masking | Tier 1 • 1D `parallel` | PASS |
| `02_fused_rmsnorm.py` | Mixed tile + broadcast weight + `rsqrt` | Tier 1 • 1D `parallel` | PASS |
| `03_fused_swiglu.py` | Fused SiLU gating (`tl.sigmoid`) | Tier 1 • 1D `parallel` | PASS |
| `04_rope.py` | Multi-output rotary position embedding | Tier 1 • 1D `parallel` | PASS |
| `05_blocked_matmul.py` | 2D tiled GEMM + K-loop lifting | Tier 1 • 3D `(p, p, arb)` | PASS |
| `06_fused_softmax.py` | Row-wise `tl.max` + `tl.exp` + `tl.sum` | Tier 1 • 1D `parallel` | PASS |
| `07_gelu_tanh.py` | Polynomial tanh GeLU activation | Tier 1 • 1D `parallel` | PASS |
| `08_layernorm_mixed_precision.py` | `bf16`/`f32` `tl.cast` + variance reduction | Tier 1 • 1D `parallel` | PASS |
| `09_scev_pointer_matmul.py` | Loop-carried `a_ptrs += BLOCK_K` SCEV | Tier 1 • 3D `(p, p, arb)` | PASS |
| `10_block_ptr_matmul.py` | `tl.make_block_ptr` + `tl.advance` | Tier 1 • 3D `(p, p, arb)` | PASS |
| `11_liger_rmsnorm_constexpr.py` | Mixed-rank `(1, BLOCK)` + 1D weight + `constexpr` | Tier 1 • 1D `parallel` | PASS (`0.000e+00`) |

## Scope & Honest Limitations

* **Verification backend:** Automated CI verification runs JAX Pallas with `interpret=True` on CPU, proving lowering semantics and numerical parity rather than measuring live TPU silicon MFU or closed-source Mosaic compiler pass rates.
* **Performance portability:** GPU-tuned tile shapes (e.g. `1×128` or `64×32`) compile cleanly and trigger `[W202]` alignment warnings, but reaching peak TPU MXU/VPU utilization still requires re-tiling to `8×128` / `128×128` multiples and software pipelining.
* **Unlowerable GPU intrinsics:** Raw NVIDIA PTX (`tl.inline_asm_elementwise`) and CUDA warp primitives are rejected upfront.

## License

MIT — see [LICENSE](LICENSE).
