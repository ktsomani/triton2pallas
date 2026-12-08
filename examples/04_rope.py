import triton
import triton.language as tl

@triton.jit
def rope_kernel(x_even_ptr, x_odd_ptr, cos_ptr, sin_ptr, out_even_ptr, out_odd_ptr, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xe = tl.load(x_even_ptr + offs)
    xo = tl.load(x_odd_ptr + offs)
    c = tl.load(cos_ptr + offs)
    s = tl.load(sin_ptr + offs)
    tl.store(out_even_ptr + offs, xe * c - xo * s)
    tl.store(out_odd_ptr + offs, xe * s + xo * c)