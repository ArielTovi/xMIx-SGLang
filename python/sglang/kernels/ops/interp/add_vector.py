"""Masked steering add: ``x[row, :] += coeff * vec`` for the rows an app is on for.

Coverage: ``x`` is 2-D ``[rows, hidden]`` with contiguous rows (any row
stride), fp16 / bf16 / fp32; ``vec`` is ``[hidden]``, any of those dtypes;
``coeff`` is a 1-element fp32 tensor on the device, so a captured CUDA graph
picks up a new value written into it with ``copy_``. The sum is computed in
fp32 and rounded once to ``x``'s dtype. CUDA (Triton); tested on sm70.

``mask`` selects rows: row ``r`` is changed only when bit ``bit`` of
``mask[r]`` (int64) is set. Rows that are off are not read or written, so they
stay bit-identical. ``mask=None`` changes every row.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _add_vector_masked_kernel(
    x_ptr,
    vec_ptr,
    coeff_ptr,
    mask_ptr,
    x_row_stride,
    hidden,
    bit,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_MASK:
        if ((tl.load(mask_ptr + row) >> bit) & 1) == 0:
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
) -> torch.Tensor:
    """In place ``x[r] += coeff * vec`` for rows ``r`` whose ``mask`` bit is set.

    Launches one program per row of ``x``; with a mask, ``mask`` must have at
    least ``x.shape[0]`` entries. Returns ``x``.
    """
    if x.dim() != 2 or x.stride(1) != 1:
        raise ValueError("x must be 2-D with contiguous rows")
    hidden = x.shape[1]
    if vec.shape != (hidden,) or not vec.is_contiguous():
        raise ValueError(f"vec must be contiguous with shape ({hidden},)")
    if coeff.numel() != 1 or coeff.dtype != torch.float32:
        raise ValueError("coeff must be a 1-element fp32 tensor")
    if mask is not None:
        if mask.dtype != torch.int64 or mask.dim() != 1:
            raise ValueError("mask must be a 1-D int64 tensor")
        if mask.shape[0] < x.shape[0]:
            raise ValueError("mask has fewer entries than x has rows")
        if not 0 <= bit < 64:
            raise ValueError("bit must be in [0, 64)")
    rows = x.shape[0]
    if rows == 0:
        return x
    _add_vector_masked_kernel[(rows,)](
        x,
        vec,
        coeff,
        mask if mask is not None else x,
        x.stride(0),
        hidden,
        bit,
        HAS_MASK=mask is not None,
        BLOCK=_BLOCK,
    )
    return x
