import triton
import triton.language as tl


@triton.jit
def fused_swiglu_kernel(gate_ptr, up_ptr, out_ptr, BLOCK_SIZE: tl.constexpr = 128):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    gate = tl.load(gate_ptr + offs)
    up = tl.load(up_ptr + offs)
    silu = gate * tl.sigmoid(gate)
    tl.store(out_ptr + offs, silu * up)