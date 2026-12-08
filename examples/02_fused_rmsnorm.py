import triton
import triton.language as tl

@triton.jit
def fused_snorm_kernel(x_ptr: object, w_ptr: object, out_ptr: object, eps: object, BLOCK_N: tl.constexpr = 128) -> Any:
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(x_ptr + offs)
    w = tl.load(w_ptr + offs)
    sq = x * x
    mean_sq = tl.sum(sq, axis=0) / BLOCK_N
    inv_rms = tl.rsqrt(mean_sq + eps)
    tl.store(out_ptr + offs, x * inv_rms * w)