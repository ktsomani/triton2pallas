import triton
import triton.language as tl


@triton.jit
def liger_rmsnorm_kernel(
        x_ptr,
        x_row_stride,
        y_ptr,
        y_row_stride,
        w_ptr,
        eps,
        OFFSET: tl.constexpr = 0,
        CAST_F32: tl.constexpr = 1,
        BLOCK_SIZE: tl.constexpr = 128,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    x_row_ptr = x_ptr + row_idx * x_row_stride
    y_row_ptr = y_ptr + row_idx * y_row_stride

    x = tl.load(x_row_ptr + col_offsets)
    w = tl.load(w_ptr + col_offsets)

    if CAST_F32:
        x_f32 = tl.cast(x, tl.float32)
    else:
        x_f32 = x

    mean_square = tl.sum(x_f32 * x_f32, axis=0) / BLOCK_SIZE
    rstd = tl.rsqrt(mean_square + eps)
    normed = x_f32 * rstd

    if OFFSET:
        out = normed * (w + 1.0)
    else:
        out = normed * w

    tl.store(y_row_ptr + col_offsets, out)