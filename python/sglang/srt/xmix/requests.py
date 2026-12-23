"""Per-request app selection: validation, mask bits, cache key and the per-token mask."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import torch

from sglang.srt.runtime_context import get_observability
from sglang.srt.xmix.config import (
    AddVectorSpec,
    XmixAppsConfig,
    app_digest,
    cond_probe,
    is_write,
    load_xmix_apps,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardMode


class _AppEntry(msgspec.Struct, frozen=True):
    bit: int
    writes: bool
    # None for an app that writes nothing, so it does not split the prefix cache.
    cache_tag: Optional[str]


@functools.lru_cache(maxsize=1)
def _entries(config_path: str) -> dict[str, _AppEntry]:
    config = load_xmix_apps(config_path)
    return {
        spec.name: _AppEntry(
            bit=i,
            writes=is_write(spec),
            cache_tag=_cache_tag(config, spec) if is_write(spec) else None,
        )
        for i, spec in enumerate(config.apps)
    }


def _cache_tag(config: XmixAppsConfig, spec: AddVectorSpec) -> str:
    probe = None if spec.cond is None else cond_probe(config, spec)
    return f"{spec.name}:{app_digest(spec, probe)}"


def _apps() -> dict[str, _AppEntry]:
    path = get_observability().xmix_apps
    return {} if path is None else _entries(path)


def validate_request_apps(names: Optional[Sequence[str]], *, stream: bool) -> None:
    if not names:
        return
    apps = _apps()
    if not apps:
        raise ValueError(
            "xmix_apps given, but the server was launched without --xmix-apps."
        )
    unknown = sorted(set(names) - apps.keys())
    if unknown:
        raise ValueError(
            f"Unknown xMIx apps {unknown}; this server has {sorted(apps)}."
        )
    reads = sorted(n for n in set(names) if not apps[n].writes)
    if stream and reads:
        # Read values are attached when the request finishes, which a stream never waits for.
        raise ValueError(f"xMIx read apps {reads} do not support streaming yet.")


class RequestApps(msgspec.Struct, frozen=True):
    # Bit i set means the write app with bit i runs on every token of the request.
    mask: int
    # Appended to the request's radix-cache extra_key; None when no app writes.
    cache_key: Optional[str]
    # Read apps whose values the request gets back, in file order.
    reads: tuple[str, ...] = ()


NO_APPS = RequestApps(mask=0, cache_key=None)


def resolve_request_apps(names: Optional[Sequence[str]]) -> RequestApps:
    if not names:
        return NO_APPS
    apps = _apps()
    picked = sorted({(apps[n].bit, n) for n in names})
    mask = 0
    for bit, n in picked:
        if apps[n].writes:
            mask |= 1 << bit
    tags = [apps[n].cache_tag for _, n in picked if apps[n].writes]
    return RequestApps(
        mask=_to_int64(mask),
        cache_key=("xmix=" + ",".join(tags)) if tags else None,
        reads=tuple(n for _, n in picked if not apps[n].writes),
    )


def _to_int64(mask: int) -> int:
    # Bit 63 makes the value negative as an int64; the kernel shifts it arithmetically
    # and tests only the low bit, so the sign is harmless.
    return mask - (1 << 64) if mask >= 1 << 63 else mask


def build_token_mask(
    *,
    reqs: Sequence[Req],
    forward_mode: ForwardMode,
    extend_seq_lens: Optional[Sequence[int]],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """One int64 per token of the forward, in batch row order; None if no request has apps."""
    masks = [req.xmix.mask for req in reqs]
    if not any(masks):
        return None
    if forward_mode.is_decode():
        counts = [1] * len(reqs)
    elif forward_mode.is_extend() and not forward_mode.is_target_verify():
        counts = list(extend_seq_lens)
    else:
        raise NotImplementedError(f"xMIx apps do not support {forward_mode}")
    if len(counts) != len(masks):
        raise RuntimeError(f"{len(counts)} extend lengths for {len(masks)} requests")
    per_token = torch.repeat_interleave(
        torch.tensor(masks, dtype=torch.int64), torch.tensor(counts, dtype=torch.int64)
    )
    return per_token.to(device)
