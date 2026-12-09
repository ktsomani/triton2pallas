import triton
import triton.language as tl


@triton.jit
def flash_attention_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        N_CTX,
        HEAD_DIM: tl.constexpr = 128,
        BLOCK_M: tl.constexpr = 128,
        BLOCK_N: tl.constexpr = 128,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :])
    k_ptrs = k_ptr + offs_n[:, None] * HEAD_DIM + offs_d[None, :]
    v_ptrs = v_ptr + offs_n[:, None] * HEAD_DIM + offs_d[None, :]

    m_i = tl.full((BLOCK_M, 1), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M, 1), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    for start_n in range(0, N_CTX, BLOCK_N):
        k = tl.load(k_ptrs)
        v = tl.load(v_ptrs)
        qk = tl.dot(q, tl.trans(k))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1, keep_dims=True))
        p = tl.exp(qk - m_ij)
        l_ij = tl.sum(p, axis=1, keep_dims=True)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha + tl.dot(p, v)
        m_i = m_ij
        k_ptrs += BLOCK_N * HEAD_DIM
        v_ptrs += BLOCK_N * HEAD_DIM

    out = acc / l_i
    tl.store(out_ptr + offs_m[:, None] * HEAD_DIM + offs_d[None, :], out)