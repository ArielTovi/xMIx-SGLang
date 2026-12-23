"""Hook implementations that xMIx apps install into slots."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch

from sglang.kernels.ops.interp.add_vector import add_vector_masked

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class AddVector:
    """Write hook: ``hidden_states[r] += coeff * vector`` on rows whose mask has ``bit``.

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
    ):
        if vector.dim() != 1:
            raise ValueError("an add_vector app needs a 1-D vector")
        self.vector = vector.to(device=device, dtype=torch.float32).contiguous()
        self.coeff = torch.tensor([coeff], dtype=torch.float32, device=device)
        self.bit = bit
        self.mask = mask

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        _check_float_rows(hidden_states, op="add_vector")
        return add_vector_masked(
            hidden_states, self.vector, self.coeff, mask=self.mask, bit=self.bit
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


def _check_float_rows(hidden_states: torch.Tensor, *, op: str) -> None:
    if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        # A quantized slot input (e.g. an fp8 norm read) carries a scale the hook ignores.
        raise TypeError(f"{op} needs float rows, got {hidden_states.dtype}")
