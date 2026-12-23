"""Hook implementations that xMIx apps install into slots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.interp.add_vector import add_vector_masked

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class AddVector:
    """Write hook: ``hidden_states[r] += coeff * vector`` on rows whose mask has ``bit``.

    ``vector`` stays fp32; ``coeff`` is a device tensor so it can change under a
    graph. ``mask`` is the model's fixed token-mask buffer.
    """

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
        if hidden_states.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            # A quantized slot input (e.g. an fp8 norm read) carries a scale the add ignores.
            raise TypeError(f"add_vector needs float rows, got {hidden_states.dtype}")
        return add_vector_masked(
            hidden_states, self.vector, self.coeff, mask=self.mask, bit=self.bit
        )
