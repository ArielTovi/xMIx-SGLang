# SPDX-License-Identifier: Apache-2.0
"""The parts of xMIx's DSL SPEC that its parser reads (xMIx commit a129222).

Op names, arities, methods and constructor-arg schemas are xMIx's, so the same
``.xmix`` files parse to the same IR. xMIx's codegen-only fields (class paths,
apply anchors, plug wiring) are left out: ``sglang.srt.xmix.compile`` lowers
the IR to apps instead.
"""

from __future__ import annotations

from typing import Optional

import msgspec


class OpSpec(msgspec.Struct, frozen=True):
    """A head op usable as ``m.<verb>(<Op>(args).<method>)``."""

    flag: str  # "w" or "r"
    arity: int  # positional symbolic args in the synthesized form
    method: str  # trailing attribute that names the installed callable
    # Constructor schema for the preamble-built form: {name: default}; a None
    # default means required. Defaults are injected into the preamble text.
    args: Optional[dict[str, Optional[str]]] = None


class CompareSpec(msgspec.Struct, frozen=True):
    """A comparison usable inside ``.cond(<Probe>.<compare>(args)...)``."""

    arity: int


SPEC = {
    "ops": {
        # Synthesized form: m.write(SteeringVector(arg1).run).
        "SteeringVector": OpSpec(flag="w", arity=1, method="run"),
        "SteeringVectorDotSubtractNormalized": OpSpec(
            flag="w",
            arity=0,
            method="run",
            args={
                "hidden_size": "self.model_config.hidden_size",
                "max_tokens": "2048",
                "steering_vector": None,
                "vec_indices": None,
                "dtype": "self.model_config.dtype",
                "device": "self.device",
            },
        ),
        "SteeringVectorAdder": OpSpec(
            flag="w",
            arity=0,
            method="run",
            args={
                "r": None,
                "scales": None,
                "vec_indices": None,
                "n_vecs_per_token": None,
            },
        ),
        "SteeringVectorScaledAdder": OpSpec(
            flag="w",
            arity=0,
            method="run",
            args={"r": None, "coeff": None, "max_tokens": "2048"},
        ),
        "SteeringLinear": OpSpec(
            flag="w",
            arity=0,
            method="run",
            args={"W": None, "b": None, "vec_indices": None, "max_tokens": "2048"},
        ),
        "LinearProbe": OpSpec(
            flag="r",
            arity=0,
            method="run",
            args={"weights": None, "bias": None, "max_tokens": "2048"},
        ),
    },
    # .cond(LinearProbe.biggerThan(w, t).layer([..]).submodule(".."))
    "cond_ops": {
        "LinearProbe": {
            "flag": "r",
            "arity": 2,
            "method": "run",
            "compares": {"biggerThan": CompareSpec(arity=2)},
        },
    },
    # .cond(<prebuilt>.gates("buffer").layer(..)[.submodule(..)])
    "cond_instances": {
        "CondProjCosSim": {
            "flag": "r",
            "method": "run",
            "scope": "layer",
            "args": {
                "condition_projector": None,
                "threshold": None,
                "max_tokens": "2048",
            },
        },
        "EOLTokenDetector": {
            "flag": "r",
            "method": "run",
            "scope": "model",
            "args": {
                "eol_token_ids": None,
                "vocab_size": "self.vocab_size",
                "max_tokens": "2048",
                "device": "self.device",
            },
        },
    },
    # xMIx's DSL names three of the four slots; norm.pre_attn is JSON-only.
    "submodules": {"attention.post": {}, "mlp.post": {}, "norm.pre_mlp": {}},
    # The `#model:` pragma's accepted names. Slots make the model family moot here.
    "models": {"llama": {}, "qwen": {}, "mixtral": {}},
    "default_model": "llama",
}
