"""The ``--xmix-apps`` JSON file: its schema and the mask bit of each app."""

from __future__ import annotations

import hashlib
import re
from typing import Literal, Union

import msgspec

# The per-token mask is one int64; bit i belongs to the i-th app in the file.
MAX_APPS = 64
_NAME = re.compile(r"[A-Za-z0-9_.-]+")
# Ops whose hook writes the residual stream; they change the KV of later tokens.
WRITE_OPS = frozenset({"add_vector"})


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
        config = msgspec.json.decode(f.read(), type=XmixAppsConfig)
    names = [spec.name for spec in config.apps]
    if len(names) > MAX_APPS:
        raise ValueError(f"at most {MAX_APPS} xMIx apps, got {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError(f"xMIx app names must be unique, got {names}")
    bad = [n for n in names if not _NAME.fullmatch(n)]
    if bad:
        raise ValueError(f"xMIx app names may use only [A-Za-z0-9_.-], got {bad}")
    return config


def app_digest(spec: XmixAppSpec) -> str:
    """Short hash of everything that decides what the app writes, for cache keys."""
    h = hashlib.sha256(msgspec.json.encode(spec))
    with open(spec.vector, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]
