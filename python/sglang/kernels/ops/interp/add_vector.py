"""Masked steering add: ``x[row, :] += coeff * vec`` for the rows an app is on for.

Coverage: ``x`` is 2-D ``[rows, hidden]`` with contiguous rows (any row
stride), fp16 / bf16 / fp32; ``vec`` is ``[hidden]``, any of those dtypes;
``coeff`` is a 1-element fp32 tensor on the device, so a captured CUDA graph
picks up a new value written into it with ``copy_``. The sum is computed in
fp32 and rounded once to ``x``'s dtype. CUDA (Triton); tested on sm70.

Rows are selected by ``mask``/``bit`` and the optional ``gate`` (xMIx's
condition), as ``row_select`` describes. Rows that are off are not read or
written, so they stay bit-identical.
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
def _add_vector_masked_kernel(
    x_ptr,
    vec_ptr,
    coeff_ptr,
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
    coeff = tl.load(coeff_ptr).to(tl.float32)
    base = x_ptr + row * x_row_stride
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_row = cols < hidden
        x = tl.load(base + cols, mask=in_row, other=0.0).to(tl.float32)
        v = tl.load(vec_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
        tl.store(base + cols, (x + coeff * v).to(x_ptr.dtype.element_ty), mask=in_row)


def add_vector_masked(
    x: torch.Tensor,
    vec: torch.Tensor,
    coeff: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    bit: int = 0,
    *,
    gate: Optional[torch.Tensor] = None,
    threshold: Optional[torch.Tensor] = None,
    compare: str = "bigger_than",
) -> torch.Tensor:
    """In place ``x[r] += coeff * vec`` for rows ``r`` whose ``mask`` bit is set
    and whose ``gate`` passes ``threshold``.

    Launches one program per row of ``x``; ``mask`` and ``gate`` must have at
    least ``x.shape[0]`` entries. Returns ``x``.
    """
    check_rows(x)
    hidden = x.shape[1]
    if vec.shape != (hidden,) or not vec.is_contiguous():
        raise ValueError(f"vec must be contiguous with shape ({hidden},)")
    if coeff.numel() != 1 or coeff.dtype != torch.float32:
        raise ValueError("coeff must be a 1-element fp32 tensor")
    rows = x.shape[0]
    check_selection(
        rows=rows, mask=mask, bit=bit, gate=gate, threshold=threshold, compare=compare
    )
    if rows == 0:
        return x
    _add_vector_masked_kernel[(rows,)](
        x,
        vec,
        coeff,
        x_row_stride=x.stride(0),
        hidden=hidden,
        bit=bit,
        BLOCK=_BLOCK,
        **selection_args(
            x=x, mask=mask, gate=gate, threshold=threshold, compare=compare
        ),
    )
    return x
