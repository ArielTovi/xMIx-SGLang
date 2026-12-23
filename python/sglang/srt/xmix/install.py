"""Install the apps of an ``--xmix-apps`` JSON file into a model's hook slots."""

from __future__ import annotations

import logging
from typing import Optional

import torch
from torch import nn

from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.xmix.apps import AddVector, LinearProbe
from sglang.srt.xmix.config import AddVectorSpec, LinearProbeSpec, load_xmix_apps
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
    read_buffers: dict[str, torch.Tensor] = {}
    for bit, spec in enumerate(config.apps):
        if spec.slot not in SLOT_NAMES:
            raise ValueError(f"app {spec.name!r}: unknown slot {spec.slot!r}")
        layer_ids = sorted(slots) if spec.layers == "all" else sorted(set(spec.layers))
        missing = [i for i in layer_ids if i not in slots]
        if missing:
            raise ValueError(f"app {spec.name!r}: no layers {missing} in this model")
        if isinstance(spec, AddVectorSpec):
            hook = _add_vector(spec=spec, bit=bit, mask=mask, device=device)
            hooks = [hook] * len(layer_ids)
        else:
            hooks, read_buffers[spec.name] = _linear_probes(
                spec=spec,
                num_layers=len(layer_ids),
                max_num_tokens=max_num_tokens,
                device=device,
                dtype=dtype,
            )
        for i, hook in zip(layer_ids, hooks):
            slots[i].add(spec.slot, hook)
        logger.info(
            "xMIx: installed app %r (%s, bit %d) at %s on layers %s",
            spec.name,
            spec.__struct_config__.tag,
            bit,
            spec.slot,
            layer_ids,
        )
    return XmixReadsObserver(read_buffers) if read_buffers else None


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
    *, spec: AddVectorSpec, bit: int, mask: torch.Tensor, device: torch.device
) -> AddVector:
    return AddVector(
        vector=torch.load(spec.vector, map_location="cpu", weights_only=True),
        coeff=spec.coeff,
        bit=bit,
        mask=mask,
        device=device,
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
