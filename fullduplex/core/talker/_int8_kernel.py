"""Single-row CUDA projection with per-output-channel INT8 weights."""

import triton
import triton.language as tl


@triton.jit
def _gemv(
    x,
    weight,
    scale,
    bias,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    w = tl.load(
        weight + rows[:, None] * K + cols[None, :], (rows[:, None] < N) & (cols[None, :] < K), 0
    ).to(tl.float32)
    a = tl.load(x + cols, cols < K, 0).to(tl.float32)
    s = tl.load(scale + rows, rows < N, 0)
    y = tl.sum(w * a[None, :], axis=1) * s
    if HAS_BIAS:
        y += tl.load(bias + rows, rows < N, 0).to(tl.float32)
    tl.store(out + rows, y, rows < N)


def gemv(x, weight, scale, bias):
    n, k = weight.shape
    out = x.new_empty((*x.shape[:-1], n))
    rows = 4
    _gemv[(triton.cdiv(n, rows),)](
        x.contiguous(),
        weight,
        scale,
        bias,
        out,
        n,
        k,
        rows,
        triton.next_power_of_2(k),
        bias is not None,
        num_warps=4,
    )
    return out
