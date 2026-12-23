"""Masked row copy: ``x[row] = src[row]`` for the rows an app is on for.

The scatter half of xMIx's ``SteeringLinear``: ``src`` holds ``x @ W.T + b``
for every row, and only the selected rows of ``x`` take it, cast to ``x``'s
dtype.

Coverage: ``x`` and ``src`` are 2-D with contiguous rows (any row stride),
fp16 / bf16 / fp32; ``src`` has at least ``x``'s rows. Rows are selected as
``row_select`` describes; rows that are off are not read or written. CUDA
(Triton); tested on sm70.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.interp.row_select import (
    check_rows,
    check_selection,
    row_selected,
    selection_args,
)

_BLOCK = 1024


@triton.jit
def _copy_rows_masked_kernel(
    x_ptr,
    src_ptr,
    mask_ptr,
    gate_ptr,
    threshold_ptr,
    x_row_stride,
    src_row_stride,
    gate_stride,
    hidden,
    bit,
    HAS_MASK: tl.constexpr,
    COMPARE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    selected = row_selected(
        row, mask_ptr, bit, gate_ptr, gate_stride, threshold_ptr, HAS_MASK, COMPARE
    )
    if selected == 0:
        return
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_row = cols < hidden
        v = tl.load(src_ptr + row * src_row_stride + cols, mask=in_row)
        tl.store(
            x_ptr + row * x_row_stride + cols,
            v.to(x_ptr.dtype.element_ty),
            mask=in_row,
        )


def copy_rows_masked(
    x: torch.Tensor,
    src: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    bit: int = 0,
    *,
    gate: Optional[torch.Tensor] = None,
    threshold: Optional[torch.Tensor] = None,
    compare: str = "bigger_than",
) -> torch.Tensor:
    """In place ``x[r] = src[r]`` for the selected rows ``r``. Returns ``x``."""
    check_rows(x)
    check_rows(src)
    rows, hidden = x.shape
    if src.shape[1] != hidden or src.shape[0] < rows:
        raise ValueError(f"src must be [>= {rows}, {hidden}], got {tuple(src.shape)}")
    check_selection(
        rows=rows, mask=mask, bit=bit, gate=gate, threshold=threshold, compare=compare
    )
    if rows == 0:
        return x
    _copy_rows_masked_kernel[(rows,)](
        x,
        src,
        x_row_stride=x.stride(0),
        src_row_stride=src.stride(0),
        hidden=hidden,
        bit=bit,
        BLOCK=_BLOCK,
        **selection_args(
            x=x, mask=mask, gate=gate, threshold=threshold, compare=compare
        ),
    )
    return x
