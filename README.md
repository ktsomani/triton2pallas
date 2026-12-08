# triton2pallas

Compile a subset of Triton kernels to readable JAX/Pallas Python for Google Cloud TPUs. The Rust CLI recovers tiled memory accesses, audits them against TPU constraints, and emits a Python module with an optional CPU verification harness.

## Quick start

You need a stable Rust toolchain and Python with JAX installed. The compiler parses Triton source directly, so compiling the examples requires no Triton installation.

```sh
cargo build --release
python -m pip install jax
cargo run --release -- compile examples/01_vector_add.py --verify --out target/vector_add_pallas.py
python target/vector_add_pallas.py
```

The compiler prints the recovered block shapes and index maps, grid dimension semantics, estimated peak VMEM, and any alignment warnings. The generated harness compares the Pallas result with a JAX reference. For vector addition, expect a line like this.

```text
[vector_add_kernel] PASS | max_abs_err=0.000e+00
```

## What the compiler does

```mermaid
flowchart LR
    A["Triton Python"] --> B["Typed TileIR"]
    B --> C["Affine access recovery"]
    C --> D["TPU constraint audit"]
    D --> E["JAX/Pallas Python"]
```

1. **Lower to TileIR.** The frontend parses `@triton.jit` functions and lowers operations to typed SSA values.
2. **Recover tile accesses.** The affine pass follows pointer arithmetic back to base buffers and derives a Pallas `BlockSpec` for each buffer.
3. **Audit TPU constraints.** The audit infers parallel or arbitrary grid dimensions, flags alignment waste, and rejects kernels whose estimated VMEM use exceeds the selected target's budget.
4. **Emit Python.** The generated wrapper binds JAX inputs and Pallas references. Read/write buffers use Pallas input/output aliasing so loads after a store see the updated tile.

For vector addition, the pointer expression `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` becomes a block shape of `(BLOCK_SIZE,)` and an index map of `lambda pid_0: (pid_0,)`. Each program receives the slice it needs and computes directly on its tile.

Use `--dump-ir` to inspect TileIR and `--out` to save the generated module.

```sh
cargo run -- compile examples/05_blocked_matmul.py --target tpu-v6e --dump-ir --out target/matmul_pallas.py
```

| Target flag | Assumed VMEM capacity per core |
| --- | ---: |
| `tpu-v5e` | 16 MiB |
| `tpu-v5p` | 32 MiB |
| `tpu-v6e` (default) | 32 MiB |

## Examples

| Kernel | Demonstrates |
| --- | --- |
| [Vector addition](examples/01_vector_add.py) | A one-dimensional grid and masked tail accesses in the Triton source |
| [Fused RMSNorm](examples/02_fused_rmsnorm.py) | A tile-local reduction and scalar epsilon |
| [Fused SwiGLU](examples/03_fused_swiglu.py) | Fused sigmoid and elementwise arithmetic |
| [RoPE](examples/04_rope.py) | Four input buffers and two outputs |
| [Blocked matrix multiplication](examples/05_blocked_matmul.py) | A two-dimensional grid and tile-local dot products |

## Verification

Run `cargo test --all-targets` for the Rust tests. The [CI workflow](.github/workflows/ci.yml) also generates all five examples and compares their outputs against JAX references in Pallas CPU interpretation mode.

For hardware testing, open the [TPU verification notebook](examples/colab-tpu-verification.ipynb) in Google Colab, select a TPU under **Runtime → Change runtime type**, and choose **Run all**. The notebook contains the five generated examples and a read-after-write regression. It disables interpretation and checks that the outputs reside on TPU. Hardware results are pending.

The generated wrapper defaults to `interpret=False`. Pass `interpret=True` to invoke it on CPU. For a new kernel, supply your own reference implementation because the generated verification harness recognizes the bundled kernel patterns by name.

## Current scope

This compiler targets statically tiled kernels with affine memory accesses. It diagnoses unsupported constructs such as indirect gathers, atomics, and `while` loops. The emitter uses full-tile reference reads and writes and pads one-dimensional tails. Triton masks and load fallback values have limited coverage, so check the generated code and compare results for new kernels that depend on them.
