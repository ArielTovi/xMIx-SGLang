"""Install the apps of an ``--xmix-apps`` JSON file into a model's hook slots."""

from __future__ import annotations

import logging

import torch
from torch import nn

from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.xmix.apps import AddVector
from sglang.srt.xmix.config import XmixAppSpec, load_xmix_apps
from sglang.srt.xmix.slots import (
    SLOT_NAMES,
    XmixLayerSlots,
    layer_slots_of,
    token_mask_of,
)

logger = logging.getLogger(__name__)


def install_xmix_apps(
    *, model: nn.Module, config_path: str, device: torch.device, max_num_tokens: int
):
    """``max_num_tokens`` bounds the token rows of any forward, padding included."""
    _check_supported()
    slots = layer_slots_of(model)
    if not slots:
        raise ValueError(f"{type(model).__name__} has no xMIx hook slots")
    if not all(s.is_empty() for s in slots.values()):
        raise RuntimeError("xMIx apps are already installed in this model")
    mask = token_mask_of(model).allocate(max_num_tokens=max_num_tokens, device=device)
    config = load_xmix_apps(config_path)
    for bit, spec in enumerate(config.apps):
        _install_one(spec=spec, bit=bit, mask=mask, slots=slots, device=device)


def _check_supported() -> None:
    # Each refusal is a place where hidden-state rows stop being this rank's
    # whole tokens in batch order, which the per-token mask assumes.
    if get_parallel().tp_size > 1:
        # mlp.post holds a partial sum under TP; hooks must move into the boundary.
        raise ValueError("xMIx apps support tensor parallel size 1 only")
    if get_parallel().pp_size > 1:
        raise ValueError("xMIx apps do not support pipeline parallelism yet")
    if get_spec().speculative_algorithm is not None:
        raise ValueError("xMIx apps do not support speculative decoding yet")
    if get_exec().overlap.enable_two_batch_overlap:
        raise ValueError("xMIx apps do not support two-batch overlap yet")
    if get_exec().dllm.dllm_algorithm is not None:
        raise ValueError("xMIx apps do not support diffusion LLMs")


def _install_one(
    *,
    spec: XmixAppSpec,
    bit: int,
    mask: torch.Tensor,
    slots: dict[int, XmixLayerSlots],
    device: torch.device,
) -> None:
    if spec.slot not in SLOT_NAMES:
        raise ValueError(f"app {spec.name!r}: unknown slot {spec.slot!r}")
    layer_ids = sorted(slots) if spec.layers == "all" else spec.layers
    missing = [i for i in layer_ids if i not in slots]
    if missing:
        raise ValueError(f"app {spec.name!r}: no layers {missing} in this model")
    hook = AddVector(
        vector=torch.load(spec.vector, map_location="cpu", weights_only=True),
        coeff=spec.coeff,
        bit=bit,
        mask=mask,
        device=device,
    )
    for i in layer_ids:
        slots[i].hooks[spec.slot].append(hook)
    logger.info(
        "xMIx: installed app %r (%s, bit %d) at %s on layers %s",
        spec.name,
        spec.op,
        bit,
        spec.slot,
        layer_ids,
    )
