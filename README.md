# triton2pallas

A deterministic Rust compiler and static TPU hardware verifier that lowers `@triton.jit` kernels into runnable **JAX/Pallas TPU Mosaic** modules.

`triton2pallas` parses Python Triton kernels into a typed SSA IR (`TileIR`), inlines `@triton.jit` helpers, evaluates `tl.constexpr` branches, recovers affine/SCEV `BlockSpec`s, auto-retiles `(1, BLOCK)` GPU rows into TPU-native `(8, BLOCK)` tiles, lowers fused loop kernels like FlashAttention via `pl.ds` dynamic slicing, audits Cloud TPU VMEM and `8×128` alignment, and emits verified `pl.pallas_call` modules.

## Architecture

```text
@triton.jit (.py)  or  TTIR dump (.ttir / .mlir)
   │
   ▼  rustpython-parser + Helper Inlining + tl.constexpr Partial Evaluation
Typed SSA TileIR (Structured For / If / While Regions)
   │
   ▼  Affine + SCEV Loop Pointer Recurrence + TPU Auto-Retiling (--retile)
BlockSpec Synthesis (Mixed-Rank, make_block_ptr/advance, pl.ds HBM Slicing)
   │
   ▼  Static TPU Hardware Audit (v5e / v5p / v6e)
VMEM Live-Range Budget • 8×128 Alignment • 3-Tier Classification
   │
   ▼  JAX / Pallas Codegen + IR-Driven Verification Harness
Runnable pl.pallas_call (.py) + interpret=True / Cloud TPU Mosaic Parity
```

### Compiler Capabilities (v0.4.0)
* **`tl.constexpr` Partial Evaluation & Helper Inlining:** Evaluates compile-time constants, prunes dead `if CONSTEXPR:` branches (e.g. `IS_CAUSAL`, `CAST_F32`, Gemma `OFFSET`), and statically inlines same-module `@triton.jit` helper functions (including tuple returns).
* **SCEV Pointer Recurrence & `pl.ds` Dynamic Slicing:** Lifts pure matmul K-loops (`a_ptrs += BLOCK_K`, `tl.make_block_ptr` / `tl.advance`) into 3D Pallas grids, and lowers fused online-softmax loops (like **FlashAttention**) into Tier 2 HBM refs sliced with `pl.ds(iv, BLOCK_N)` inside `jax.lax.fori_loop`.
* **Automatic TPU Re-Tiling (`--retile`):** Vectorizes GPU-style 1-row-per-program `(1, BLOCK)` kernels into TPU-native `(8, BLOCK)` tiles and promotes row reductions to `axis=-1, keepdims=True`, eliminating `87.5%` VPU sublane padding waste.
* **Masked Tile & Layout Ops:** Lowers masked `tl.load(..., mask, other)` / `tl.store(..., mask)` to `jnp.where(...)`, plus `tl.permute`, `tl.join`, `tl.split`, and `tl.interleave`.

## 3-Tier Lowering Model

| Tier | Target Execution | Lowered Constructs |
| :--- | :--- | :--- |
| **Tier 1 — Native TPU Mosaic** | Static VMEM DMA (`BlockSpec`), MXU `jnp.dot`, VPU elementwise & reductions | Affine pointer math, mixed-rank inputs (2D + 1D), `--retile` `(8, 128)` vectorization, SCEV matmul K-loops, `tl.make_block_ptr`/`tl.advance`, folded `tl.constexpr` branches, inlined `@triton.jit` helpers |
| **Tier 2 — Emulated Dynamic Pallas** | `pltpu.MemorySpace.HBM` refs + `pl.ds` slicing + structured JAX control flow | Fused loop-carried kernels (**FlashAttention**), indirect gathers (`x_ptr + loaded_idx`), runtime `if`/`else` (`lax.cond`), `while` (`lax.while_loop`) |
| **Tier 3 — XLA Fallback** | Serialized `arbitrary` grid updates | GPU-only atomics (`tl.atomic_add`, `atomic_max`, `atomic_min`, `atomic_xchg`) |
| **Hard Rejection** | Compile-time error (`E003` / `E201` / `E101`) | Raw NVIDIA PTX (`tl.inline_asm_elementwise`), VMEM budget overflow, or non-affine accesses under `--strict-mosaic` |

## Static Audit & `--retile` Example

Liger-Kernel's RMSNorm assigns 1 row per Triton program (`(1, 128)`), leaving 7 of 8 TPU VPU sublanes empty. `triton2pallas` flags the `87.5%` waste by default and eliminates it automatically with `--retile`:

```text
# Default audit detects GPU-to-TPU geometry mismatch:
[W202] Warning: TPU 8x128 alignment warning on `x_ptr[dim 0] (1)` (size 1): 87.5% padding waste
    ╭─[examples/11_liger_rmsnorm_constexpr.py:22:9]
    │
 22 │     x = tl.load(x_row_ptr + col_offsets)
    │         ────────────────┬───────────────
    │                         ╰───────────────── TPU 8x128 alignment warning on `x_ptr[dim 0] (1)` (size 1): 87.5% padding waste
────╯

# With --retile: 0 warnings, BlockSpec((8, BLOCK_SIZE), ...), exact parity:
[triton2pallas] liger_rmsnorm_kernel | tpu-v6e | Tier 1 (Native TPU Mosaic) | VMEM 0.14% (46080 / 33554432 B) | grid_rank=1 (parallel)
[liger_rmsnorm_kernel] PASS | max_abs_err=0.000e+00
```

## TTIR Input

`compile`, `audit` and `ir` also accept a textual **TTIR** dump (Triton's own IR) and detect it from the content. This skips the Python frontend, so autotuned configs, imported helpers and Python-level metaprogramming are already resolved by Triton.

```bash
triton2pallas compile examples/ttir/12_flash_attention.ttir --target tpu-v6e --verify -o flash_attn.py

# Older dumps print arguments as %arg0, %arg1, ...: supply the names yourself
triton2pallas compile tests/fixtures/older_syntax_matmul.ttir --arg-names a_ptr,b_ptr,c_ptr,K,N
```

* **Stage:** dump TTIR *after* Triton's inliner and *before* `convert-triton-to-tritongpu`. TTGIR (tensors with a layout encoding) and remaining `tt.call`s are rejected.
* **Constexprs are baked in:** `--const` is an error on TTIR input. Re-dump the kernel with the values you want.
* **Argument names matter:** length parameters such as `n_elements` default to the input's length by name, so an unnamed `%arg3` defaults to `0`.
* **Not lowered:** argmax/argmin and custom reduction combiners, unsigned comparisons, early `return` (`cf.cond_br`), inline PTX.

The files in `examples/ttir/` were generated by Triton 3.9.0 with `tests/dump_ttir.py` (Linux, no GPU needed), targeting `cuda:80`. `tests/ttir_parity.py` checks that each computes the same result through both frontends. Tensor descriptors work when Triton has rewritten them to pointers, which it does for CUDA capability below 90.

## Quickstart

```bash
cargo build --release
cargo test --all-targets

# Compile Liger RMSNorm with automatic (8, 128) TPU re-tiling + verification
triton2pallas compile examples/11_liger_rmsnorm_constexpr.py --target tpu-v6e --retile --verify -o liger_tpu.py
python liger_tpu.py

# Compile FlashAttention with Tier 2 HBM pl.ds loop slicing + verification
triton2pallas compile examples/12_flash_attention.py --target tpu-v6e --verify -o flash_attn.py
python flash_attn.py

# Inspect typed SSA TileIR after constexpr folding
triton2pallas ir examples/11_liger_rmsnorm_constexpr.py --const OFFSET=1
```

## Reference Kernel Suite (12 Kernels)

| Kernel | Key Pattern Tested | Tier & Grid | Verification (`interpret=True`) |
| :--- | :--- | :--- | :--- |
| `01_vector_add.py` | 1D affine load/store + `jnp.where` masking | Tier 1 • 1D `parallel` | PASS (`0.000e+00`) |
| `02_fused_rmsnorm.py` | Mixed tile + broadcast weight + `rsqrt` | Tier 1 • 1D `parallel` | PASS |
| `03_fused_swiglu.py` | Fused SiLU gating (`tl.sigmoid`) | Tier 1 • 1D `parallel` | PASS |
| `04_rope.py` | Multi-output rotary position embedding | Tier 1 • 1D `parallel` | PASS |
| `05_blocked_matmul.py` | 2D tiled GEMM + K-loop lifting | Tier 1 • 3D `(p, p, arb)` | PASS |
| `06_fused_softmax.py` | Row-wise `tl.max` + `tl.exp` + `tl.sum` | Tier 1 • 1D `parallel` | PASS |
| `07_gelu_tanh.py` | Polynomial tanh GeLU activation | Tier 1 • 1D `parallel` | PASS |
| `08_layernorm_mixed_precision.py` | `bf16`/`f32` `tl.cast` + variance reduction | Tier 1 • 1D `parallel` | PASS |
| `09_scev_pointer_matmul.py` | Loop-carried `a_ptrs += BLOCK_K` SCEV | Tier 1 • 3D `(p, p, arb)` | PASS |
| `10_block_ptr_matmul.py` | `tl.make_block_ptr` + `tl.advance` | Tier 1 • 3D `(p, p, arb)` | PASS |
| `11_liger_rmsnorm_constexpr.py` | Mixed-rank `(1, BLOCK)` + `constexpr` + `--retile` | Tier 1 • 1D `parallel` | PASS (`0.000e+00`) |
| `12_flash_attention.py` | Fused online softmax + `pl.ds` loop slicing | Tier 2 • 1D `parallel` | PASS (`1.907e-06`) |

## Real Cloud TPU Validation

Open [`colab-tpu-verification.ipynb`](colab-tpu-verification.ipynb) on a **Google Colab TPU (v5e-1 / v2-8)** or **Kaggle TPU VM** to compile the full suite and benchmark real TPU Mosaic (`interpret=False`) execution vs JAX references.

## License

MIT — see [LICENSE](LICENSE).