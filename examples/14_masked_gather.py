import triton
import triton.language as tl


@triton.jit
def masked_gather_kernel(x_ptr, idx_ptr, scale_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    scale = tl.load(scale_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x * scale, mask=mask)
