import triton
import triton.language as tl


@triton.jit
def blocked_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        K,
        N,
        BLOCK_M: tl.constexpr = 128,
        BLOCK_K: tl.constexpr = 128,
        BLOCK_N: tl.constexpr = 128,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k[None, :]))
        b = tl.load(b_ptr + (k + offs_k[:, None]) * N + offs_n[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)