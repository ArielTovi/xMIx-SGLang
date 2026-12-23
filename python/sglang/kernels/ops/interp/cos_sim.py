"""Per-row cosine similarity: ``out[r] = x[r] . y[r] / (|x[r]| |y[r]| + 1e-8)``.

xMIx's ``CondProjCosSim`` kernel, with its formula, epsilon and single
power-of-two block, so the values match it bit for bit.

Coverage: ``x`` is 2-D ``[rows, hidden]`` with contiguous rows (any row
stride), fp16 / bf16 / fp32; ``y`` likewise (xMIx's is fp32); ``out`` is 1-D
fp32 with at least ``rows`` entries and any stride. The whole row is one
block, so ``hidden`` is at most 16384. Every row is computed. CUDA (Triton);
tested on sm70.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.interp.row_select import check_rows

_MAX_HIDDEN = 16384


@triton.jit
def _cos_sim_rows_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    x_row_stride,
    y_row_stride,
    out_stride,
    hidden: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    in_row = offs < hidden
    x = tl.load(x_ptr + row * x_row_stride + offs, mask=in_row, other=0.0).to(
        tl.float32
    )
    y = tl.load(y_ptr + row * y_row_stride + offs, mask=in_row, other=0.0).to(
        tl.float32
    )
    dot_xy = tl.sum(x * y, axis=0)
    sq_x = tl.sum(x * x, axis=0)
    sq_y = tl.sum(y * y, axis=0)
    cos_sim = dot_xy / (tl.sqrt(sq_x) * tl.sqrt(sq_y) + 1e-8)
    tl.store(out_ptr + row * out_stride, cos_sim)


def cos_sim_rows(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Writes ``out[:rows]``; returns ``out``."""
    check_rows(x)
    check_rows(y)
    rows, hidden = x.shape
    if y.shape[1] != hidden or y.shape[0] < rows:
        raise ValueError(f"y must be [>= {rows}, {hidden}], got {tuple(y.shape)}")
    if hidden > _MAX_HIDDEN:
        raise ValueError(f"hidden {hidden} is past {_MAX_HIDDEN}")
    if out.dim() != 1 or out.shape[0] < rows or out.dtype != torch.float32:
        raise ValueError(f"out must be 1-D fp32 with >= {rows} entries")
    if rows == 0:
        return out
    _cos_sim_rows_kernel[(rows,)](
        x,
        y,
        out,
        x.stride(0),
        y.stride(0),
        out.stride(0),
        hidden=hidden,
        BLOCK_H=triton.next_power_of_2(hidden),
    )
    return out
