import triton
import triton.language as tl


@triton.jit
def layernorm_mixed_kernel(
        x_ptr, w_ptr, b_ptr, out_ptr, eps, BLOCK_SIZE: tl.constexpr = 128
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs)
    w = tl.load(w_ptr + cols)
    b = tl.load(b_ptr + cols)
    x_bf16 = tl.cast(x, tl.bfloat16)
    x_f32 = tl.cast(x_bf16, tl.float32)
    mean = tl.sum(x_f32, axis=0) / BLOCK_SIZE
    diff = x_f32 - mean
    var = tl.sum(diff * diff, axis=0) / BLOCK_SIZE
    rstd = tl.rsqrt(var + eps)
    tl.store(out_ptr + offs, diff * rstd * w + b)