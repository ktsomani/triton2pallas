# triton2pallas

**Compiles GPU kernels written in [Triton](https://github.com/triton-lang/triton) into [Pallas](https://docs.jax.dev/en/latest/pallas/index.html) kernels that run on Google TPUs.** Written in Rust.

Triton kernels do not run on TPUs. This compiler reads a Triton kernel, works out which block of memory each program touches, and emits a JAX/Pallas kernel with the same result. It is designed to stop with an error when it cannot account for every part of a pointer, rather than emit a kernel that reads the wrong memory.

## Results on a real TPU

All 26 test kernels pass on a Colab TPU v5e-1, checked against NumPy. Half are Triton's Python source, and half are Triton's own compiler IR.

| Kernel (input) | GPU-sized tiles | TPU-sized tiles | Plain JAX |
| :--- | ---: | ---: | ---: |
| LayerNorm (1M elements) | 3.090 ms | **0.146 ms** | 0.156 ms |
| Softmax (1M elements) | 2.664 ms | **0.140 ms** | 0.150 ms |
| Vector add (1M elements) | 1.757 ms | **0.192 ms** | 0.173 ms |
| RMSNorm (8192 x 128) | 0.424 ms | **0.222 ms** | 0.220 ms |
| Matmul (1024 x 1024) | 0.396 ms | **0.179 ms** | 0.162 ms |
| FlashAttention (2048 x 128) | 0.546 ms | 0.578 ms (not retiled) | 0.208 ms |

Choosing TPU-sized tiles automatically made kernels up to 21x faster and brought most of them level with plain JAX. These runs are short, so launch time hides small differences: the table shows that the tiling overhead is gone, not that any kernel beats JAX.

Measured on 2026-12-16 with JAX 0.10.2. Reproduce it with the [Colab notebook](https://colab.research.google.com/github/ktsomani/triton2pallas/blob/main/examples/colab-tpu-verification.ipynb) (choose the **v5e-1 TPU** runtime).

## Example

A Triton RMSNorm kernel. Each GPU program handles 128 elements:

```python
@triton.jit
def fused_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, eps, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    w = tl.load(w_ptr + cols)
    mean_sq = tl.sum(x * x, axis=0) / BLOCK_SIZE
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(out_ptr + offs, x * rstd * w)
```

The compiler recovers the memory layout from the pointer arithmetic and stacks many GPU programs into one TPU tile (output shortened):

```python
def fused_rmsnorm_kernel_pallas_kernel(x_ptr_ref, w_ptr_ref, out_ptr_ref):
    v11 = x_ptr_ref[...]                            # (_rows, 128): one GPU program per row
    v13 = w_ptr_ref[...]
    v14 = v11 * v11
    v15 = jnp.sum(v14, axis=-1, keepdims=True)      # still one norm per GPU program
    ...
    out_ptr_ref[...] = jnp.broadcast_to(v21, out_ptr_ref.shape)

pl.pallas_call(
    fused_rmsnorm_kernel_pallas_kernel,
    in_specs=[
        pl.BlockSpec((_rows, BLOCK_SIZE), lambda pid_0: (pid_0, 0)),    # x: moves with the program
        pl.BlockSpec((BLOCK_SIZE,), lambda pid_0: (0,)),                # w: the same every time
    ],
    ...
)
```

## How it works

```text
Triton Python  ──┐
                 ├──►  TileIR  ──►  memory analysis  ──►  tiling  ──►  Pallas code
Triton IR dump ──┘    (typed SSA)   pointers→blocks     GPU→TPU size
```

1. **Two front ends, one IR.** Python source and Triton IR dumps both become `TileIR`, a small typed SSA form. Compile-time branches are folded and helper functions are inlined.
2. **Memory analysis.** A TPU kernel must declare its memory blocks up front, but a GPU kernel just computes pointers. The compiler treats each pointer as a sum of terms (program number, offset within the tile, loop step) and matches them to tensor dimensions.
3. **Tiling.** Many small GPU programs are stacked as rows of one TPU tile, when that cannot change the result.
4. **Code generation.** The output is readable Python, with an optional self-check.

| Read this | For |
| :--- | :--- |
| [`affine_recovery.rs`](src/passes/affine_recovery.rs) | Turning pointer arithmetic into memory blocks |
| [`tiling.rs`](src/passes/tiling.rs) | Deciding when GPU programs can be stacked safely |
| [`gather_hoist.rs`](src/passes/gather_hoist.rs) | Moving indexed lookups out of the kernel |
| [`lower_ttir.rs`](src/frontend/lower_ttir.rs) | Reading Triton's own IR |

## How it is tested

Passing on CPU turned out to prove much less than it seems, so there are several layers:

| Check | What it is for |
| :--- | :--- |
| Generated self-check on CPU | A quick check of any kernel you compile |
| Same kernel through both front ends | Python and Triton IR must give the same result |
| [Lowering for TPU without hardware](tests/tpu_lowering.py) | TPU-only rules. It found two kernels that passed on CPU but that JAX rejected for TPU |
| [Hand-written NumPy references](tests/tpu_hardware.py) | Written separately, so they do not share the compiler's mistakes |
| A real TPU | Speed. It showed correct kernels running up to 20x slower than plain JAX |

The worst bugs were silent: the output looked plausible but was wrong. Four examples, all now fixed or rejected:

- A matmul followed by a `relu` compiled to just the matmul.
- A loop that moved its pointer by a runtime stride read the same block every time.
- Writing this README turned up another 16 kernels, such as one that steps by `pid * 7` through 128-wide blocks, that compiled and read the wrong block. They are now [tests](tests/ttir.rs).
- The self-check compared a kernel with itself when it had no reference, and printed PASS.

## Limits

- **FlashAttention is about 3x slower than plain JAX by default.** Larger blocks, such as `BLOCK_M=1024, BLOCK_N=1024`, close most of the gap. The compiler does not choose them itself yet.
- **Row lengths are assumed, not checked.** When a kernel takes its row stride as a runtime argument, the compiler assumes the array is stored row by row with no gaps.
- **The test kernels are small.** No unmodified kernel from a production library has been tried yet.
- **Rejected with an error:** scatters, embedding-style lookups, argmax/argmin, inline PTX, and matmul loops that do other work.
- **CPU only:** atomics and `tl.cumsum`, which JAX does not accept for TPU.

The [reference page](docs/REFERENCE.md) has the full list of supported operations, Triton IR input and the kernel suite.

## Try it

You need Rust, and Python 3.11+ with `pip install jax`. No TPU or GPU is required.

```bash
git clone https://github.com/ktsomani/triton2pallas.git
cd triton2pallas
cargo install --path .

# Compile a kernel with a self-check, then run the check on CPU
triton2pallas compile examples/02_fused_rmsnorm.py --verify -o rmsnorm_tpu.py
python rmsnorm_tpu.py

# See the memory layout the compiler recovered
triton2pallas audit examples/05_blocked_matmul.py
```

## License

MIT. See [LICENSE](LICENSE).
