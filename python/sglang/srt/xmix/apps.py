"""Hook implementations that xMIx apps install into slots."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Optional

import msgspec
import torch

from sglang.kernels.ops.interp.add_vector import add_vector_masked
from sglang.kernels.ops.interp.copy_rows import copy_rows_masked
from sglang.kernels.ops.interp.cos_sim import cos_sim_rows
from sglang.kernels.ops.interp.project_out import project_out_masked

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class Gate(msgspec.Struct, frozen=True):
    """A write's condition: ``values[r] <compare> threshold`` gates row ``r``.

    ``values`` is a probe's output column for one layer and class, written
    earlier in the same forward, or a token condition's column, staged before
    the forward; ``threshold`` is a 1-element fp32 device tensor.
    """

    values: torch.Tensor
    threshold: torch.Tensor
    compare: str


def _selection(mask: torch.Tensor, bit: int, gate: Optional[Gate]) -> dict:
    """The row-selection keywords every masked write kernel takes."""
    if gate is None:
        return dict(mask=mask, bit=bit)
    return dict(
        mask=mask,
        bit=bit,
        gate=gate.values,
        threshold=gate.threshold,
        compare=gate.compare,
    )


class AddVector:
    """Write hook: ``hidden_states[r] += coeff * vector`` on rows whose mask has ``bit``
    and, with a ``gate``, whose gate passes.

    ``vector`` stays fp32; ``coeff`` is a device tensor so it can change under a
    graph. ``mask`` is the model's fixed token-mask buffer.
    """

    writes: ClassVar[bool] = True

    def __init__(
        self,
        *,
        vector: torch.Tensor,
        coeff: float,
        bit: int,
        mask: torch.Tensor,
        device: torch.device,
        gate: Optional[Gate] = None,
    ):
        if vector.dim() != 1:
            raise ValueError("an add_vector app needs a 1-D vector")
        self.vector = vector.to(device=device, dtype=torch.float32).contiguous()
        self.coeff = torch.tensor([coeff], dtype=torch.float32, device=device)
        self.bit = bit
        self.mask = mask
        self.gate = gate

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="add_vector")
        return add_vector_masked(
            hidden_states,
            self.vector,
            self.coeff,
            **_selection(self.mask, self.bit, self.gate),
        )


class ProjectOut:
    """Write hook, xMIx's SteeringVectorDotSubtractNormalized:
    ``hidden_states[r] -= (hidden_states[r] . unit) unit`` on the selected rows.

    ``unit`` is in the model dtype, normalized as xMIx normalizes it.
    """

    writes: ClassVar[bool] = True

    def __init__(
        self,
        *,
        unit: torch.Tensor,
        bit: int,
        mask: torch.Tensor,
        gate: Optional[Gate] = None,
    ):
        self.unit = unit
        self.bit = bit
        self.mask = mask
        self.gate = gate

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="project_out")
        return project_out_masked(
            hidden_states, self.unit, **_selection(self.mask, self.bit, self.gate)
        )


class Linear:
    """Write hook, xMIx's SteeringLinear: ``hidden_states[r] = hidden_states[r] @ weight.T + bias``
    on the selected rows.

    The GEMM runs on every row, as in xMIx; the selected rows are then copied
    back. Its output is allocated per call: sized by the forward, and from the
    graph's pool under capture.
    """

    writes: ClassVar[bool] = True

    def __init__(
        self,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor,
        bit: int,
        mask: torch.Tensor,
        gate: Optional[Gate] = None,
    ):
        self.weight = weight
        self.bias = bias
        self.bit = bit
        self.mask = mask
        self.gate = gate

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="linear")
        out = torch.mm(hidden_states, self.weight.T)
        out.add_(self.bias)
        return copy_rows_masked(
            hidden_states, out, **_selection(self.mask, self.bit, self.gate)
        )


class LinearProbe:
    """Read hook, xMIx's LinearProbe: ``out[:n] = sigmoid(x @ weights.T + bias)``.

    Runs on every row (cuBLAS cannot skip rows) and returns ``hidden_states``
    unchanged. ``out`` is this layer's ``[max_tokens, classes]`` slice of the
    app's read buffer; the reads observer copies out the rows a request owns.
    """

    writes: ClassVar[bool] = False

    def __init__(
        self,
        *,
        weights: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
    ):
        self.weights = weights
        self.bias = bias
        self.out = out

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="linear_probe")
        out = self.out[: hidden_states.shape[0]]
        torch.mm(hidden_states, self.weights.T, out=out)
        out.add_(self.bias)
        torch.sigmoid_(out)
        return hidden_states


class CosSim:
    """Read hook, xMIx's CondProjCosSim score:
    ``out[r] = cos(x[r], tanh(x[r].float() @ projector.T))`` in fp32, every row.

    ``out`` is this layer's ``[max_tokens]`` column of the app's read buffer;
    the GEMM's input and output are allocated per call, as xMIx's are.
    """

    writes: ClassVar[bool] = False

    def __init__(self, *, projector: torch.Tensor, out: torch.Tensor):
        self.projector = projector
        self.out = out

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="cos_sim")
        projected = torch.mm(hidden_states.float(), self.projector.T)
        projected.tanh_()
        cos_sim_rows(hidden_states, projected, self.out)
        return hidden_states


def _check_float_rows(hidden_states: torch.Tensor, *, op: str) -> None:
    if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        # A quantized slot input (e.g. an fp8 norm read) carries a scale the hook ignores.
        raise TypeError(f"{op} needs float rows, got {hidden_states.dtype}")
