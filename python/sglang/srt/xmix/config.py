"""The ``--xmix-apps`` JSON file: its schema and the mask bit of each app."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Optional, Union

import msgspec

# The per-token mask is one int64; bit i belongs to the i-th app in the file.
MAX_APPS = 64
_NAME = re.compile(r"[A-Za-z0-9_.-]+")


class _AppSpec(
    msgspec.Struct,
    frozen=True,
    forbid_unknown_fields=True,
    tag_field="op",
    kw_only=True,
):
    name: str
    slot: str
    layers: Union[list[int], Literal["all"]]
    # Where the app came from, e.g. the .xmix file and line it was compiled from.
    source: Optional[str] = None


class CondSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """xMIx's ``.cond(LinearProbe.biggerThan(...))``: gate a write per row on a probe value.

    The row is written only if ``probe``'s output at ``layer``, class ``cls``,
    computed earlier in the same forward, compares true against ``threshold``.
    """

    probe: str
    layer: int
    compare: Literal["bigger_than", "smaller_than"]
    threshold: float
    cls: int = 0


class AddVectorSpec(_AppSpec, tag="add_vector"):
    """Write: ``x += coeff * vector`` on the rows of the requests that name the app."""

    # Path to a torch.save'd 1-D tensor of length hidden_size.
    vector: str
    coeff: float = 1.0
    cond: Optional[CondSpec] = None


class LinearProbeSpec(_AppSpec, tag="linear_probe"):
    """Read: ``sigmoid(x @ weights.T + bias)`` on every row, as xMIx's LinearProbe."""

    # torch.save'd tensors: weights (classes, hidden) or (hidden,); bias (classes,) or 0-D.
    weights: str
    bias: str


XmixAppSpec = Union[AddVectorSpec, LinearProbeSpec]


def is_write(spec: XmixAppSpec) -> bool:
    """Writes change the KV of later tokens, so they split the prefix cache."""
    return isinstance(spec, AddVectorSpec)


class XmixAppsConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    apps: list[XmixAppSpec]
    # The serving dtype a compiled file was made for; its tensors were rounded to it.
    dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None


def load_xmix_apps(path: str) -> XmixAppsConfig:
    with open(path, "rb") as f:
        config = msgspec.json.decode(f.read(), type=XmixAppsConfig)
    names = [spec.name for spec in config.apps]
    if len(names) > MAX_APPS:
        raise ValueError(f"at most {MAX_APPS} xMIx apps, got {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError(f"xMIx app names must be unique, got {names}")
    bad = [n for n in names if not _NAME.fullmatch(n)]
    if bad:
        raise ValueError(f"xMIx app names may use only [A-Za-z0-9_.-], got {bad}")
    by_name = {spec.name: spec for spec in config.apps}
    for spec in config.apps:
        if isinstance(spec, AddVectorSpec) and spec.cond is not None:
            _check_cond(spec.name, spec.cond, by_name)
    return config


def _check_cond(name: str, cond: CondSpec, by_name: dict[str, XmixAppSpec]) -> None:
    probe = by_name.get(cond.probe)
    if probe is None:
        raise ValueError(f"app {name!r}: cond names unknown app {cond.probe!r}")
    if not isinstance(probe, LinearProbeSpec):
        raise ValueError(f"app {name!r}: cond app {cond.probe!r} is not a linear_probe")
    if cond.cls < 0:
        raise ValueError(f"app {name!r}: cond cls must be >= 0, got {cond.cls}")


def cond_probe(config: XmixAppsConfig, spec: AddVectorSpec) -> LinearProbeSpec:
    (probe,) = [s for s in config.apps if s.name == spec.cond.probe]
    return probe


def app_digest(spec: AddVectorSpec, probe: Optional[LinearProbeSpec] = None) -> str:
    """Short hash of everything that decides what the app writes, for cache keys.

    ``probe`` is the app's condition probe, which decides where it writes.
    """
    h = hashlib.sha256(msgspec.json.encode(spec))
    paths = [spec.vector]
    if probe is not None:
        h.update(msgspec.json.encode(probe))
        paths += [probe.weights, probe.bias]
    for path in paths:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]
