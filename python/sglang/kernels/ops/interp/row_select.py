"""Which rows an interp write touches: the per-token mask bit and the optional gate.

Shared by the masked write kernels. Row ``r`` is selected when bit ``bit`` of
``mask[r]`` (int64) is set, or every row with ``mask=None``; and, with a
``gate``, when ``gate[r] > threshold`` (``"bigger_than"``) or ``<``
(``"smaller_than"``), compared in fp32. NaN never passes. ``gate`` is 1-D with
any element stride; ``threshold`` is a 1-element fp32 device tensor, so a
captured graph sees a new value written into it.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

COMPARES = {"bigger_than": 1, "smaller_than": 2}


@triton.jit
def row_selected(
    row,
    mask_ptr,
    bit,
    gate_ptr,
    gate_stride,
    threshold_ptr,
    HAS_MASK: tl.constexpr,
    COMPARE: tl.constexpr,
):
    ok = row >= 0
    if HAS_MASK:
        ok = ok & (((tl.load(mask_ptr + row) >> bit) & 1) != 0)
    if COMPARE != 0:
        g = tl.load(gate_ptr + row * gate_stride).to(tl.float32)
        t = tl.load(threshold_ptr)
        # A NaN gate fails both compares.
        if COMPARE == 1:
            ok = ok & (g > t)
        else:
            ok = ok & (g < t)
    return ok


def check_selection(
    *,
    rows: int,
    mask: Optional[torch.Tensor],
    bit: int,
    gate: Optional[torch.Tensor],
    threshold: Optional[torch.Tensor],
    compare: str,
) -> None:
    if mask is not None:
        if mask.dtype != torch.int64 or mask.dim() != 1:
            raise ValueError("mask must be a 1-D int64 tensor")
        if mask.shape[0] < rows:
            raise ValueError("mask has fewer entries than x has rows")
        if not 0 <= bit < 64:
            raise ValueError("bit must be in [0, 64)")
    if (gate is None) != (threshold is None):
        raise ValueError("gate and threshold go together")
    if gate is not None:
        if gate.dim() != 1 or gate.shape[0] < rows:
            raise ValueError("gate must be 1-D with at least as many entries as x rows")
        if not gate.dtype.is_floating_point:
            raise ValueError("gate must be a float tensor")
        if threshold.numel() != 1 or threshold.dtype != torch.float32:
            raise ValueError("threshold must be a 1-element fp32 tensor")
        if compare not in COMPARES:
            raise ValueError(f"compare must be one of {sorted(COMPARES)}")


def selection_args(
    *,
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    threshold: Optional[torch.Tensor],
    compare: str,
) -> dict:
    """Kernel keyword arguments for ``row_selected``; ``x`` fills unused pointers."""
    return dict(
        mask_ptr=mask if mask is not None else x,
        gate_ptr=gate if gate is not None else x,
        threshold_ptr=threshold if threshold is not None else x,
        gate_stride=gate.stride(0) if gate is not None else 0,
        HAS_MASK=mask is not None,
        COMPARE=0 if gate is None else COMPARES[compare],
    )


def check_rows(x: torch.Tensor) -> None:
    if x.dim() != 2 or x.stride(1) != 1:
        raise ValueError("x must be 2-D with contiguous rows")
