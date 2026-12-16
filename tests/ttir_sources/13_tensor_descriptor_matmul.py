"""Only compiled through TTIR: the Python frontend does not support tensor descriptors."""
import triton
import triton.language as tl


@triton.jit
def tensor_descriptor_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr = 128,
        BLOCK_K: tl.constexpr = 128,
        BLOCK_N: tl.constexpr = 128,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    a_d = tl.make_tensor_descriptor(a_ptr, [M, K], [K, 1], [BLOCK_M, BLOCK_K])
    b_d = tl.make_tensor_descriptor(b_ptr, [K, N], [N, 1], [BLOCK_K, BLOCK_N])
    c_d = tl.make_tensor_descriptor(c_ptr, [M, N], [N, 1], [BLOCK_M, BLOCK_N])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = a_d.load([pid_m * BLOCK_M, k])
        b = b_d.load([k, pid_n * BLOCK_N])
        acc += tl.dot(a, b)
    c_d.store([pid_m * BLOCK_M, pid_n * BLOCK_N], acc)
