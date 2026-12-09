import triton
import triton.language as tl


@triton.jit
def rope_kernel(
        x_even_ptr,
        x_odd_ptr,
        cos_ptr,
        sin_ptr,
        out_even_ptr,
        out_odd_ptr,
        BLOCK_SIZE: tl.constexpr = 128,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x_e = tl.load(x_even_ptr + offs)
    x_o = tl.load(x_odd_ptr + offs)
    c = tl.load(cos_ptr + offs)
    s = tl.load(sin_ptr + offs)
    out_e = x_e * c - x_o * s
    out_o = x_e * s + x_o * c
    tl.store(out_even_ptr + offs, out_e)
    tl.store(out_odd_ptr + offs, out_o)