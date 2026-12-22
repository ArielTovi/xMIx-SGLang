"""Install the apps of an ``--xmix-apps`` JSON file into a model's hook slots."""

from __future__ import annotations

import logging
from typing import Literal, Union

import msgspec
import torch
from torch import nn

from sglang.srt.runtime_context import get_parallel
from sglang.srt.xmix.apps import AddVector
from sglang.srt.xmix.slots import SLOT_NAMES, XmixLayerSlots, layer_slots_of

logger = logging.getLogger(__name__)


class XmixAppSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    op: Literal["add_vector"]
    slot: str
    layers: Union[list[int], Literal["all"]]
    # Path to a torch.save'd 1-D tensor of length hidden_size.
    vector: str
    coeff: float = 1.0


class XmixAppsConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    apps: list[XmixAppSpec]


def load_xmix_apps(path: str) -> XmixAppsConfig:
    with open(path, "rb") as f:
        return msgspec.json.decode(f.read(), type=XmixAppsConfig)


def install_xmix_apps(*, model: nn.Module, config_path: str, device: torch.device):
    if get_parallel().tp_size > 1:
        # mlp.post holds a partial sum under TP; hooks must move into the boundary.
        raise ValueError("xMIx apps support tensor parallel size 1 only")
    slots = layer_slots_of(model)
    if not slots:
        raise ValueError(f"{type(model).__name__} has no xMIx hook slots")
    if not all(s.is_empty() for s in slots.values()):
        raise RuntimeError("xMIx apps are already installed in this model")
    config = load_xmix_apps(config_path)
    for spec in config.apps:
        _install_one(spec=spec, slots=slots, device=device)


def _install_one(
    *, spec: XmixAppSpec, slots: dict[int, XmixLayerSlots], device: torch.device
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
        device=device,
    )
    for i in layer_ids:
        slots[i].hooks[spec.slot].append(hook)
    logger.info(
        "xMIx: installed app %r (%s) at %s on layers %s",
        spec.name,
        spec.op,
        spec.slot,
        layer_ids,
    )
