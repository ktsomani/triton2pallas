import triton
import triton.language as tl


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