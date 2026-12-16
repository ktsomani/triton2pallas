# triton2pallas

A deterministic Rust compiler and static TPU hardware verifier that lowers `@triton.jit` kernels into runnable **JAX/Pallas TPU Mosaic** modules.

`triton2pallas` parses Python Triton kernels into a typed SSA IR (`TileIR`), inlines `@triton.jit` helpers, evaluates `tl.constexpr` branches, recovers affine/SCEV `BlockSpec`s, picks TPU-sized tiles automatically, lowers fused loop kernels like FlashAttention via `pl.ds` dynamic slicing, audits Cloud TPU VMEM and `8×128` alignment, and emits verified `pl.pallas_call` modules.

## Architecture

```text
@triton.jit (.py)  or  TTIR dump (.ttir / .mlir)
   │
   ▼  rustpython-parser + Helper Inlining + tl.constexpr Partial Evaluation
Typed SSA TileIR (Structured For / If / While Regions)
   │
   ▼  Affine + SCEV Loop Pointer Recurrence + TPU Auto-Tiling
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
* **SCEV Pointer Recurrence & `pl.ds` Dynamic Slicing:** Lifts pure matmul K-loops (`a_ptrs += BLOCK_K`, `tl.make_block_ptr` / `tl.advance`) into 3D Pallas grids, and lowers fused online-softmax loops (like **FlashAttention**) into Tier 2 HBM refs whose `pl.ds(iv, BLOCK_N)` blocks are copied into VMEM scratch buffers inside `jax.lax.fori_loop`.
* **Automatic TPU Tiling:** GPU kernels use small tiles because thousands of programs run at once. On TPU, one program handles many of those tiles as rows of an `(rows, BLOCK)` tile, and plain matmuls use blocks of up to 512. Per-tile math such as a norm still sees exactly one original tile. Inputs of any length are padded. A kernel that cannot be widened safely keeps its own tiles, or is an error if it uses one-row tiles, which Pallas rejects on TPU.
* **Masked Tile & Layout Ops:** Lowers masked `tl.load(..., mask, other)` / `tl.store(..., mask)` to `jnp.where(...)`, plus `tl.permute`, `tl.join`, `tl.split`, and `tl.interleave`.

## 3-Tier Lowering Model

| Tier | Target Execution | Lowered Constructs |
| :--- | :--- | :--- |
| **Tier 1 — Native TPU Mosaic** | Static VMEM DMA (`BlockSpec`), MXU `jnp.dot`, VPU elementwise & reductions | Affine pointer math, mixed-rank inputs (2D + 1D), automatic row tiling, plain SCEV matmul K-loops (any other work in or after the loop is an error), `tl.make_block_ptr`/`tl.advance`, folded `tl.constexpr` branches, inlined `@triton.jit` helpers |
| **Tier 2 — Emulated Dynamic Pallas** | `pltpu.MemorySpace.HBM` refs + `pl.ds` block copies into VMEM + structured JAX control flow | Fused loop-carried kernels (**FlashAttention**), indirect gathers (`x_ptr + loaded_idx`, looked up in JAX before the kernel), runtime `if`/`else` (`lax.cond`), `while` (`lax.while_loop`) |
| **Tier 3 — XLA Fallback** | Serialized `arbitrary` grid updates | GPU-only atomics (`tl.atomic_add`, `atomic_max`, `atomic_min`, `atomic_xchg`) |
| **Hard Rejection** | Compile-time error (`E003` / `E201` / `E101`) | Raw NVIDIA PTX (`tl.inline_asm_elementwise`), VMEM budget overflow, scatters and other data-dependent addresses (plus all gathers under `--strict-mosaic`) |

> **Known gaps.** A gather lowers only when its index is computed from loaded values alone, so embedding-style lookups (`table + idx * DIM + offs`) are rejected. Out-of-range indices are clipped. `tl.cumsum` runs only with `interpret=True`, because Pallas has no TPU lowering for it. Loop kernels such as FlashAttention keep the block sizes you give them, so pass larger ones for speed (for example `BLOCK_M=1024, BLOCK_N=1024`). Atomics run only with `interpret=True`: JAX rejects them for TPU, because they read HBM directly.

## Automatic Tiling Example

Liger-Kernel's RMSNorm handles one row per Triton program. On TPU, each program handles up to 64K elements, and the wrapper picks `_rows` from the input shape:

```text
$ triton2pallas audit examples/11_liger_rmsnorm_constexpr.py
Kernel: liger_rmsnorm_kernel
  Tier:       Tier 1 (Native TPU Mosaic)
  BlockSpec:  x_ptr (Input, Vmem) shape=[Param("_rows"), Param("BLOCK_SIZE")] idx=["pid_0", "0"]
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

# Compile Liger RMSNorm + verification
triton2pallas compile examples/11_liger_rmsnorm_constexpr.py --target tpu-v6e --verify -o liger_tpu.py
python liger_tpu.py

# Compile FlashAttention with Tier 2 block copies from HBM + verification
triton2pallas compile examples/12_flash_attention.py --target tpu-v6e --verify -o flash_attn.py
python flash_attn.py

# Inspect typed SSA TileIR after constexpr folding
triton2pallas ir examples/11_liger_rmsnorm_constexpr.py --const OFFSET=1
```

## Reference Kernel Suite (13 Kernels)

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
| `11_liger_rmsnorm_constexpr.py` | Mixed-rank `(1, BLOCK)` + `constexpr` + row tiling | Tier 1 • 1D `parallel` | PASS (`7.153e-07`) |
| `12_flash_attention.py` | Fused online softmax + `pl.ds` loop slicing | Tier 2 • 1D `parallel` | PASS (`1.907e-06`) |
| `14_masked_gather.py` | `x_ptr + loaded_idx` with masks | Tier 2 • 1D `parallel` | PASS (`0.000e+00`) |

## TPU Status

On 2026-12-16 all 26 example kernels passed on a Colab TPU v5e-1 with JAX 0.10.2, checked against NumPy at full matmul precision. Median times at the default precision, for the Python versions:

| Kernel (input) | 128-wide tiles | Automatic tiles | Plain JAX |
| :--- | ---: | ---: | ---: |
| Vector add (1M elements) | 1.757 ms | 0.192 ms | 0.173 ms |
| Softmax (1M elements) | 2.664 ms | 0.140 ms | 0.150 ms |
| LayerNorm (1M elements) | 3.090 ms | 0.146 ms | 0.156 ms |
| RMSNorm (8192 x 128) | 0.424 ms | 0.222 ms | 0.220 ms |
| Matmul (1024 x 1024) | 0.396 ms | 0.179 ms | 0.162 ms |
| FlashAttention (2048 x 128) | 0.546 ms | 0.578 ms (not widened) | 0.208 ms |

These runs are short enough that fixed launch time is a large share of them, and repeated runs vary by tens of percent. They show that the tile overhead is gone, not that any kernel beats plain JAX.

* **`--verify`** checks numerical results on CPU with `interpret=True`, which skips TPU-only rules.
* **`tests/tpu_lowering.py`** checks, without hardware, that JAX accepts every example kernel for v5e, v5p and v6e. It does not run the TPU's own compiler.
* **[`colab-tpu-verification.ipynb`](examples/colab-tpu-verification.ipynb)** builds the current compiler on a Colab TPU (choose **v5e-1**), runs every kernel with `tests/tpu_hardware.py`, checks the results against NumPy, and times each one against plain JAX.

## License

MIT — see [LICENSE](LICENSE).