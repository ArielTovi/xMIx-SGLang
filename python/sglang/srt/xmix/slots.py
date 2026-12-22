"""Hook slots: fixed places in a decoder layer's forward where xMIx apps run.

A model calls ``self.xmix.run(slot, hidden_states, forward_batch)`` at each
slot. Hooks are installed before CUDA-graph capture, so the kernels they launch
are captured into the graphs; a slot with no hooks launches nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from torch import nn

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Slots the models call today; more follow as models wire them in.
SLOT_NAMES = ("mlp.post",)


class XmixHook(Protocol):
    def __call__(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor: ...


class XmixLayerSlots(nn.Module):
    """The ordered hook list of each slot in one decoder layer.

    An ``nn.Module`` without parameters or buffers, so the installer finds it
    with ``model.modules()`` and weight loading never sees it.
    """

    def __init__(self, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.hooks: dict[str, list[XmixHook]] = {name: [] for name in SLOT_NAMES}

    def run(
        self, slot: str, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        for hook in self.hooks[slot]:
            hidden_states = hook(hidden_states, forward_batch)
        return hidden_states

    def is_empty(self) -> bool:
        return not any(self.hooks.values())


def layer_slots_of(model: nn.Module) -> dict[int, XmixLayerSlots]:
    return {m.layer_id: m for m in model.modules() if isinstance(m, XmixLayerSlots)}
