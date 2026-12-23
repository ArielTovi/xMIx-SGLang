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
    """xMIx's ``.cond(...)`` on a probe: gate a write per row on a read app's value.

    The row is written only if ``probe``'s output at ``layer``, class ``cls``,
    computed earlier in the same forward, compares true against ``threshold``.
    ``probe`` is a ``linear_probe`` (``biggerThan``) or ``cos_sim``
    (``CondProjCosSim``) app.
    """

    probe: str
    layer: int
    compare: Literal["bigger_than", "smaller_than"]
    threshold: float
    cls: int = 0


class TokenCondSpec(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """xMIx's ``EOLTokenDetector`` condition: write a row only if its input token
    id is in a set."""

    # torch.save'd 1-D integer tensor of token ids.
    token_ids: str


class _WriteSpec(_AppSpec, kw_only=True):
    # At most one of the two conditions.
    cond: Optional[CondSpec] = None
    token_cond: Optional[TokenCondSpec] = None


class AddVectorSpec(_WriteSpec, tag="add_vector"):
    """Write: ``x += coeff * vector`` on the rows of the requests that name the app."""

    # Path to a torch.save'd 1-D tensor of length hidden_size.
    vector: str
    coeff: float = 1.0


class ProjectOutSpec(_WriteSpec, tag="project_out"):
    """Write, xMIx's SteeringVectorDotSubtractNormalized: ``x -= (x . u) u``,
    ``u = vector / |vector|``."""

    # torch.save'd 1-D tensor of length hidden_size, in the serving dtype.
    vector: str


class LinearSpec(_WriteSpec, tag="linear"):
    """Write, xMIx's SteeringLinear: ``x = x @ weight.T + bias``."""

    # torch.save'd tensors: weight (hidden, hidden), bias (hidden,).
    weight: str
    bias: str


class LinearProbeSpec(_AppSpec, tag="linear_probe"):
    """Read: ``sigmoid(x @ weights.T + bias)`` on every row, as xMIx's LinearProbe."""

    # torch.save'd tensors: weights (classes, hidden) or (hidden,); bias (classes,) or 0-D.
    weights: str
    bias: str


class CosSimSpec(_AppSpec, tag="cos_sim"):
    """Read, xMIx's CondProjCosSim score: ``cos(x, tanh(x @ projector.T))`` in fp32,
    one class."""

    # torch.save'd (hidden, hidden) tensor, used in fp32.
    projector: str


WriteSpec = Union[AddVectorSpec, ProjectOutSpec, LinearSpec]
ReadSpec = Union[LinearProbeSpec, CosSimSpec]
XmixAppSpec = Union[
    AddVectorSpec, ProjectOutSpec, LinearSpec, LinearProbeSpec, CosSimSpec
]


def is_write(spec: XmixAppSpec) -> bool:
    """Writes change the KV of later tokens, so they split the prefix cache."""
    return isinstance(spec, _WriteSpec)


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
        if is_write(spec):
            _check_conds(spec, by_name)
    return config


def _check_conds(spec: WriteSpec, by_name: dict[str, XmixAppSpec]) -> None:
    name = spec.name
    if spec.cond is not None and spec.token_cond is not None:
        raise ValueError(f"app {name!r}: give cond or token_cond, not both")
    cond = spec.cond
    if cond is None:
        return
    probe = by_name.get(cond.probe)
    if probe is None:
        raise ValueError(f"app {name!r}: cond names unknown app {cond.probe!r}")
    if not isinstance(probe, (LinearProbeSpec, CosSimSpec)):
        raise ValueError(
            f"app {name!r}: cond app {cond.probe!r} is not a linear_probe or cos_sim"
        )
    if cond.cls < 0:
        raise ValueError(f"app {name!r}: cond cls must be >= 0, got {cond.cls}")


def cond_probe(config: XmixAppsConfig, spec: WriteSpec) -> ReadSpec:
    (probe,) = [s for s in config.apps if s.name == spec.cond.probe]
    return probe


def tensor_files(spec: XmixAppSpec) -> list[str]:
    """Every tensor file the app reads, its token condition's included."""
    if isinstance(spec, (AddVectorSpec, ProjectOutSpec)):
        files = [spec.vector]
    elif isinstance(spec, LinearSpec):
        files = [spec.weight, spec.bias]
    elif isinstance(spec, LinearProbeSpec):
        files = [spec.weights, spec.bias]
    else:
        files = [spec.projector]
    if is_write(spec) and spec.token_cond is not None:
        files.append(spec.token_cond.token_ids)
    return files


def app_digest(spec: WriteSpec, probe: Optional[ReadSpec] = None) -> str:
    """Short hash of everything that decides what the app writes, for cache keys.

    ``probe`` is the app's condition probe, which decides where it writes.
    """
    h = hashlib.sha256(msgspec.json.encode(spec))
    paths = tensor_files(spec)
    if probe is not None:
        h.update(msgspec.json.encode(probe))
        paths += tensor_files(probe)
    for path in paths:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]
