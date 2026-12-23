"""Install the apps of an ``--xmix-apps`` JSON file into a model's hook slots."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch import nn

from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.xmix.apps import AddVector, Gate, LinearProbe
from sglang.srt.xmix.config import (
    AddVectorSpec,
    LinearProbeSpec,
    XmixAppsConfig,
    cond_probe,
    load_xmix_apps,
)
from sglang.srt.xmix.reads import XmixReadsObserver
from sglang.srt.xmix.slots import SLOT_NAMES, layer_slots_of, token_mask_of

logger = logging.getLogger(__name__)


def install_xmix_apps(
    *,
    model: nn.Module,
    config_path: str,
    device: torch.device,
    dtype: torch.dtype,
    max_num_tokens: int,
) -> Optional[XmixReadsObserver]:
    """``max_num_tokens`` bounds the token rows of any forward, padding included.

    Returns the forward observer that delivers read values, or None without read apps.
    """
    _check_supported()
    slots = layer_slots_of(model)
    if not slots:
        raise ValueError(f"{type(model).__name__} has no xMIx hook slots")
    if not all(s.is_empty() for s in slots.values()):
        raise RuntimeError("xMIx apps are already installed in this model")
    mask = token_mask_of(model).allocate(max_num_tokens=max_num_tokens, device=device)
    config = load_xmix_apps(config_path)
    if config.dtype is not None and config.dtype != str(dtype).removeprefix("torch."):
        raise ValueError(
            f"{config_path} was compiled for {config.dtype}, but the model runs in "
            f"{str(dtype).removeprefix('torch.')}; compile it again with --dtype"
        )
    layers = {
        spec.name: _layer_ids(spec=spec, model_layers=sorted(slots))
        for spec in config.apps
    }
    # Probes first, so a conditional write can point at its probe's buffer.
    read_buffers: dict[str, torch.Tensor] = {}
    hooks: dict[str, list] = {}
    for spec in config.apps:
        if isinstance(spec, LinearProbeSpec):
            hooks[spec.name], read_buffers[spec.name] = _linear_probes(
                spec=spec,
                num_layers=len(layers[spec.name]),
                max_num_tokens=max_num_tokens,
                device=device,
                dtype=dtype,
            )
    for bit, spec in enumerate(config.apps):
        if isinstance(spec, AddVectorSpec):
            gate = _gate(spec=spec, config=config, layers=layers, buffers=read_buffers)
            hook = _add_vector(spec=spec, bit=bit, mask=mask, device=device, gate=gate)
            hooks[spec.name] = [hook] * len(layers[spec.name])
    for bit, spec in enumerate(config.apps):
        for i, hook in zip(layers[spec.name], hooks[spec.name]):
            slots[i].add(spec.slot, hook)
        logger.info(
            "xMIx: installed app %r (%s, bit %d) at %s on layers %s",
            spec.name,
            spec.__struct_config__.tag,
            bit,
            spec.slot,
            layers[spec.name],
        )
    return XmixReadsObserver(read_buffers) if read_buffers else None


def _layer_ids(*, spec, model_layers: list[int]) -> list[int]:
    if spec.slot not in SLOT_NAMES:
        raise ValueError(f"app {spec.name!r}: unknown slot {spec.slot!r}")
    layer_ids = model_layers if spec.layers == "all" else sorted(set(spec.layers))
    missing = [i for i in layer_ids if i not in model_layers]
    if missing:
        raise ValueError(f"app {spec.name!r}: no layers {missing} in this model")
    return layer_ids


def _gate(
    *,
    spec: AddVectorSpec,
    config: XmixAppsConfig,
    layers: dict[str, list[int]],
    buffers: dict[str, torch.Tensor],
) -> Optional[Gate]:
    """The probe column the write reads, after checking it runs earlier in the forward."""
    cond = spec.cond
    if cond is None:
        return None
    probe = cond_probe(config, spec)
    probe_layers = layers[probe.name]
    if cond.layer not in probe_layers:
        raise ValueError(
            f"app {spec.name!r}: cond layer {cond.layer} is not one of "
            f"{probe.name!r}'s layers {probe_layers}"
        )
    buffer = buffers[probe.name]
    num_classes = buffer.shape[2]
    if cond.cls >= num_classes:
        raise ValueError(
            f"app {spec.name!r}: cond cls {cond.cls}, but {probe.name!r} has "
            f"{num_classes} classes"
        )
    # Same slot is fine: reads run before writes there.
    first_write = (layers[spec.name][0], SLOT_NAMES.index(spec.slot))
    if (cond.layer, SLOT_NAMES.index(probe.slot)) > first_write:
        raise ValueError(
            f"app {spec.name!r}: its probe {probe.name!r} at layer {cond.layer} "
            f"{probe.slot} must run before the write's first layer "
            f"{first_write[0]} {spec.slot}"
        )
    return Gate(
        values=buffer[probe_layers.index(cond.layer), :, cond.cls],
        threshold=torch.tensor(
            [cond.threshold], dtype=torch.float32, device=buffer.device
        ),
        compare=cond.compare,
    )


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


def _add_vector(
    *,
    spec: AddVectorSpec,
    bit: int,
    mask: torch.Tensor,
    device: torch.device,
    gate: Optional[Gate],
) -> AddVector:
    return AddVector(
        vector=torch.load(spec.vector, map_location="cpu", weights_only=True),
        coeff=spec.coeff,
        bit=bit,
        mask=mask,
        device=device,
        gate=gate,
    )


def _linear_probes(
    *,
    spec: LinearProbeSpec,
    num_layers: int,
    max_num_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[list[LinearProbe], torch.Tensor]:
    """One probe per layer, sharing the weights; each writes its slice of one buffer."""
    weights = torch.load(spec.weights, map_location="cpu", weights_only=True)
    bias = torch.load(spec.bias, map_location="cpu", weights_only=True)
    if weights.dim() == 1:
        weights = weights.unsqueeze(0)
    if bias.dim() == 0:
        bias = bias.unsqueeze(0)
    if weights.dim() != 2 or bias.dim() != 1:
        raise ValueError(
            f"app {spec.name!r}: weights must be 1-D or 2-D, bias 0-D or 1-D"
        )
    num_classes = weights.shape[0]
    if bias.shape[0] != num_classes:
        raise ValueError(
            f"app {spec.name!r}: bias has {bias.shape[0]} entries "
            f"for {num_classes} classes"
        )
    # As xMIx's LinearProbe: weights, bias and output in the model dtype.
    weights = weights.to(device=device, dtype=dtype).contiguous()
    bias = bias.to(device=device, dtype=dtype).contiguous()
    buffer = torch.zeros(
        num_layers, max_num_tokens, num_classes, device=device, dtype=dtype
    )
    probes = [
        LinearProbe(weights=weights, bias=bias, out=buffer[j])
        for j in range(num_layers)
    ]
    return probes, buffer
