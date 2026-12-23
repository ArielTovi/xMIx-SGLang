"""Hook slots: fixed places in a decoder layer's forward where xMIx apps run.

A model calls ``self.xmix.run(slot, hidden_states, forward_batch)`` at each
slot. Hooks are installed before CUDA-graph capture, so the kernels they launch
are captured into the graphs; a slot with no hooks launches nothing.

Which requests an app touches is the per-token mask in ``XmixTokenMask``: a
model owns one, and stages each forward's mask into it outside every graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Protocol

import torch
from torch import nn

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# xMIx's four slots, in forward order: the normed attention input, the o_proj
# output, the normed MLP input and the down_proj output. All are [tokens, hidden].
SLOT_NAMES = ("norm.pre_attn", "attention.post", "norm.pre_mlp", "mlp.post")


class XmixHook(Protocol):
    # False for a read: it returns its input unchanged.
    writes: bool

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

    def add(self, slot: str, hook: XmixHook) -> None:
        hooks = self.hooks[slot]
        if hook.writes:
            hooks.append(hook)
        else:
            # Reads see the slot's value before any write in the same slot.
            hooks.insert(sum(not h.writes for h in hooks), hook)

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


class XmixTokenMask(nn.Module):
    """The fixed mask buffer that every hook kernel reads: int64 per token row.

    Graphs capture its address, so a forward's mask is copied into its head and
    every row past it is zero: padded rows and requests without apps stay untouched.
    """

    def __init__(self):
        super().__init__()
        self.buffer: Optional[torch.Tensor] = None
        # Rows [0, _dirty_rows) may be non-zero; everything after is zero.
        self._dirty_rows = 0

    def allocate(self, *, max_num_tokens: int, device: torch.device) -> torch.Tensor:
        if self.buffer is not None:
            raise RuntimeError("the xMIx token mask is already allocated")
        self.buffer = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        return self.buffer

    def stage(self, forward_batch: ForwardBatch) -> None:
        """Run before each forward, on the forward stream and outside graph capture."""
        if self.buffer is None or torch.cuda.is_current_stream_capturing():
            return
        mask = forward_batch.xmix_mask
        n = 0 if mask is None else mask.shape[0]
        if n > self.buffer.shape[0]:
            raise RuntimeError(
                f"{n} tokens exceed the xMIx mask buffer of {self.buffer.shape[0]}"
            )
        if n:
            self.buffer[:n].copy_(mask)
        if self._dirty_rows > n:
            self.buffer[n : self._dirty_rows].zero_()
        self._dirty_rows = n


def token_mask_of(model: nn.Module) -> XmixTokenMask:
    masks = [m for m in model.modules() if isinstance(m, XmixTokenMask)]
    if len(masks) != 1:
        raise ValueError(
            f"{type(model).__name__} has {len(masks)} xMIx token masks, expected 1"
        )
    return masks[0]
