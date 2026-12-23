"""Masked projection removal: ``x[row] -= (x[row] . u) u`` for the rows an app is on for.

xMIx's ``SteeringVectorDotSubtractNormalized``: ``u`` is the unit direction,
the dot is summed in fp32, then ``x - d.to(x.dtype) * u`` in ``x``'s dtype,
written as xMIx writes it, so a row of up to 1024 elements matches it bit for
bit. (Past 1024, xMIx adds the block sums with atomics in no fixed order; we
add them in block order.)

Coverage: ``x`` is 2-D ``[rows, hidden]`` with contiguous rows (any row
stride), fp16 / bf16 / fp32; ``u`` is contiguous ``[hidden]`` in ``x``'s
dtype. Rows are selected as ``row_select`` describes; rows that are off are
not read or written. CUDA (Triton); tested on sm70.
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

# xMIx's block size; the dot's summation order depends on it.
_BLOCK = 1024


@triton.jit
def _project_out_masked_kernel(
    x_ptr,
    u_ptr,
    mask_ptr,
    gate_ptr,
    threshold_ptr,
    x_row_stride,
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
    base = x_ptr + row * x_row_stride
    d = tl.zeros((), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_row = cols < hidden
        x = tl.load(base + cols, mask=in_row, other=0.0)
        u = tl.load(u_ptr + cols, mask=in_row, other=0.0)
        d += tl.sum(x.to(tl.float32) * u.to(tl.float32), axis=0)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_row = cols < hidden
        x = tl.load(base + cols, mask=in_row)
        u = tl.load(u_ptr + cols, mask=in_row, other=0.0)
        tl.store(base + cols, x - d.to(x.dtype) * u, mask=in_row)


def project_out_masked(
    x: torch.Tensor,
    u: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    bit: int = 0,
    *,
    gate: Optional[torch.Tensor] = None,
    threshold: Optional[torch.Tensor] = None,
    compare: str = "bigger_than",
) -> torch.Tensor:
    """In place ``x[r] -= (x[r] . u) u`` for the selected rows ``r``. Returns ``x``."""
    check_rows(x)
    hidden = x.shape[1]
    if u.shape != (hidden,) or not u.is_contiguous() or u.dtype != x.dtype:
        raise ValueError(f"u must be contiguous ({hidden},) in x's dtype {x.dtype}")
    rows = x.shape[0]
    check_selection(
        rows=rows, mask=mask, bit=bit, gate=gate, threshold=threshold, compare=compare
    )
    if rows == 0:
        return x
    _project_out_masked_kernel[(rows,)](
        x,
        u,
        x_row_stride=x.stride(0),
        hidden=hidden,
        bit=bit,
        BLOCK=_BLOCK,
        **selection_args(
            x=x, mask=mask, gate=gate, threshold=threshold, compare=compare
        ),
    )
    return x
