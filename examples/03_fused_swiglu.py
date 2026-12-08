import triton
import triton.language as tl

@triton.jit
def fused_swiglu_kernel(gate_ptr: object, up_ptr: object, out_ptr: object, BLOCK_SIZE: tl.constexpr = 128) -> Any:
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    gate = tl.load(gate_ptr + offs)
    up = tl.load(up_ptr + offs)
    silu = gate * tl.sigmoid(gate)
    tl.store(out_ptr + offs, silu * up)