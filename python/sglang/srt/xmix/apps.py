"""Hook implementations that xMIx apps install into slots."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.interp.add_vector import add_vector_masked

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class AddVector:
    """Write hook: ``hidden_states[r] += coeff * vector``, in place, on every row.

    Every request is steered until the per-request mask exists. ``vector``
    stays fp32; ``coeff`` is a device tensor so it can change under a graph.
    """

    def __init__(self, *, vector: torch.Tensor, coeff: float, device: torch.device):
        if vector.dim() != 1:
            raise ValueError("an add_vector app needs a 1-D vector")
        self.vector = vector.to(device=device, dtype=torch.float32).contiguous()
        self.coeff = torch.tensor([coeff], dtype=torch.float32, device=device)

    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        return add_vector_masked(hidden_states, self.vector, self.coeff)
