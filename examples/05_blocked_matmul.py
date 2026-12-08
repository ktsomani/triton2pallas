import triton
import triton.language as tl

@triton.jit
def blocked_matmul_kernel(
        a_ptr, b_ptr, c_ptr,
        BLOCK_M: tl.constexpr = 128,
        BLOCK_K: tl.constexpr = 128,
        BLOCK_N: tl.constexpr = 128,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    a = tl.load(a_ptr + offs_m * BLOCK_K + offs_k)
    b = tl.load(b_ptr + offs_k * BLOCK_N + offs_n)
    c = tl.dot(a, b)
    tl.store(c_ptr + offs_m * BLOCK_N + offs_n, c)