"""Compile ``.xmix`` files into an ``--xmix-apps`` directory: ``apps.json`` plus tensors.

    python -m sglang.srt.xmix.compile a.xmix [b.xmix ...] --model-path M --dtype float16 -o DIR

Each file's preamble runs as Python on the CPU, as in xMIx, so compile only
files you trust. Statements lower to the apps in ``sglang.srt.xmix.config``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from types import SimpleNamespace
from typing import Any, Optional

import torch

from sglang.srt.xmix.config import load_xmix_apps
from sglang.srt.xmix.dsl.errors import XmixError
from sglang.srt.xmix.dsl.ir import CondClause, OpKind, SourceLoc, Statement
from sglang.srt.xmix.dsl.parser import _is_m_statement, parse_and_validate
from sglang.srt.xmix.dsl.spec import SPEC

_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
# Ops and conditions whose lowering is not written yet.
_STEP_4B = "is not supported yet (planned for step 4b)"


class _Recorded:
    """Stand-in for an xMIx class in the preamble: keeps its constructor arguments."""

    def __init__(self, kind: str, args: dict[str, Any]):
        self.kind = kind
        self.args = args


def _recorder(kind: str, schema: dict[str, Optional[str]]):
    keys = list(schema)

    def build(*args, **kwargs):
        if len(args) > len(keys):
            raise TypeError(f"{kind} takes at most {len(keys)} positional args")
        bound = dict(zip(keys, args))
        bound.update(kwargs)
        return _Recorded(kind, bound)

    build.__name__ = kind
    return build


def _scope(*, hidden_size: int, vocab_size: int, dtype: torch.dtype) -> dict[str, Any]:
    classes = {name: op.args for name, op in SPEC["ops"].items() if op.args is not None}
    classes.update({name: c["args"] for name, c in SPEC["cond_instances"].items()})
    model_config = SimpleNamespace(hidden_size=hidden_size, dtype=dtype)
    self = SimpleNamespace(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        device="cpu",
        model_config=model_config,
    )
    scope = {name: _recorder(name, schema) for name, schema in classes.items()}
    scope.update(torch=torch, self=self, __name__="__xmix_preamble__")
    return scope


def _run_preamble(path: str, scope: dict[str, Any]) -> None:
    """Run the file without its ``m.`` statements, so line numbers stay the file's."""
    with open(path) as f:
        tree = ast.parse(f.read(), filename=path)
    tree.body = [node for node in tree.body if not _is_m_statement(node)]
    try:
        exec(compile(tree, path, "exec"), scope)
    except Exception as e:
        tb = e.__traceback__
        line = 1
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == path:
                line = tb.tb_lineno
            tb = tb.tb_next
        raise XmixError(
            SourceLoc(path, line, 0), f"preamble raised {type(e).__name__}: {e}"
        ) from e


def _lookup(scope: dict[str, Any], name: str, loc: SourceLoc) -> Any:
    obj: Any = scope
    for i, part in enumerate(name.split(".")):
        try:
            obj = obj[part] if i == 0 else getattr(obj, part)
        except (KeyError, AttributeError):
            raise XmixError(
                loc,
                f"'{name}' is not defined; define it in the preamble or with --define",
            ) from None
    return obj


def _tensor(value: Any, *, what: str, loc: SourceLoc) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise XmixError(loc, f"{what} must be a tensor, got {type(value).__name__}")
    return value.detach().cpu()


def _number(value: Any, *, what: str, loc: SourceLoc) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise XmixError(
                loc, f"{what} must be one number, got shape {tuple(value.shape)}"
            )
        return float(value.reshape(()).item())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    raise XmixError(loc, f"{what} must be a number, got {type(value).__name__}")


def _one_row(table: torch.Tensor, *, what: str, loc: SourceLoc) -> torch.Tensor:
    """xMIx's per-row tables are indexed by batch row; we accept one row repeated."""
    rows = table.reshape(table.shape[0], -1)
    differs = (rows != rows[:1]).any(dim=1).nonzero()
    if len(differs):
        raise XmixError(
            loc,
            f"{what} row {int(differs[0])} differs from row 0; per-token tables must "
            f"repeat one row, since a batch row can belong to any request",
        )
    return table[0]


def _summed(
    r: torch.Tensor, scales: torch.Tensor, indices: torch.Tensor, n: int, loc: SourceLoc
) -> torch.Tensor:
    """sum over v < n of scales[v] * r[indices[v]], in fp32, as xMIx's kernel adds it."""
    if not 0 < n <= r.shape[0]:
        raise XmixError(
            loc, f"n_vecs_per_token is {n}, the library has {r.shape[0]} vectors"
        )
    picked = indices[:n].long()
    if bool(((picked < 0) | (picked >= r.shape[0])).any()):
        raise XmixError(
            loc, f"vec_indices {picked.tolist()} out of range for {r.shape[0]} vectors"
        )
    total = torch.zeros(r.shape[1], dtype=torch.float32)
    for v in range(n):
        total += scales[v].float() * r[picked[v]].float()
    return total


class _Lowered:
    def __init__(self):
        self.apps: list[dict[str, Any]] = []
        self.tensors: dict[str, torch.Tensor] = {}

    def save(self, name: str, tensor: torch.Tensor) -> str:
        # clone() so torch.save writes only this tensor, not a larger base storage.
        self.tensors[name] = tensor.detach().clone().contiguous()
        return name


def _layers(stmt_layers: tuple[int, ...], all_layers: bool) -> Any:
    return "all" if all_layers else list(stmt_layers)


def _write_vector(stmt: Statement, scope: dict[str, Any]) -> tuple[torch.Tensor, float]:
    loc = stmt.loc
    if stmt.instance_expr is None:
        if stmt.op_name != "SteeringVector":
            raise XmixError(loc, f"op '{stmt.op_name}' {_STEP_4B}")
        r = _tensor(_lookup(scope, stmt.args[0], loc), what=stmt.args[0], loc=loc)
        r = r.unsqueeze(0) if r.dim() == 1 else r
        n = r.shape[0]
        return _summed(r, torch.ones(n), torch.arange(n), n, loc), 1.0
    obj = _lookup(scope, stmt.instance_expr, loc)
    kind = obj.kind if isinstance(obj, _Recorded) else type(obj).__name__
    if kind == "SteeringVectorAdder":
        a = {k: _tensor(v, what=f"{kind}.{k}", loc=loc) for k, v in obj.args.items()}
        r = a["r"].unsqueeze(0) if a["r"].dim() == 1 else a["r"]
        for key, dims in (("scales", 2), ("vec_indices", 2), ("n_vecs_per_token", 1)):
            if a[key].dim() != dims:
                raise XmixError(
                    loc, f"{kind} {key} must be {dims}-D (one row per token)"
                )
        scales = _one_row(a["scales"], what="scales", loc=loc)
        indices = _one_row(a["vec_indices"], what="vec_indices", loc=loc)
        n = int(_one_row(a["n_vecs_per_token"], what="n_vecs_per_token", loc=loc))
        return _summed(r, scales, indices, n, loc), 1.0
    if kind == "SteeringVectorScaledAdder":
        r = _tensor(obj.args["r"], what="r", loc=loc)
        if r.dim() != 1:
            raise XmixError(
                loc, f"SteeringVectorScaledAdder r must be 1-D, got {tuple(r.shape)}"
            )
        # xMIx keeps coeff in r's dtype.
        coeff = torch.as_tensor(obj.args["coeff"]).reshape(1).to(r.dtype)
        return r, float(coeff.float())
    raise XmixError(loc, f"op '{kind}' {_STEP_4B}")


def _cond(
    stmt: Statement, name: str, scope: dict[str, Any], out: _Lowered
) -> dict[str, Any]:
    cond: CondClause = stmt.cond
    loc = cond.loc
    if cond.probe_op is None:
        raise XmixError(loc, f"condition '{cond.cond_cls}' {_STEP_4B}")
    if cond.probe_op != "LinearProbe" or cond.compare_op != "biggerThan":
        raise XmixError(loc, f"condition {cond.probe_op}.{cond.compare_op} {_STEP_4B}")
    if len(cond.layers) != 1:
        raise XmixError(loc, f"a condition reads one layer, got {list(cond.layers)}")
    weights = _tensor(_lookup(scope, cond.args[0], loc), what=cond.args[0], loc=loc)
    weights = weights.unsqueeze(0) if weights.dim() == 1 else weights
    if weights.dim() != 2 or weights.shape[0] != 1:
        raise XmixError(
            loc,
            f"biggerThan needs a 1-class probe, weights have shape {tuple(weights.shape)}",
        )
    bias = _tensor(_lookup(scope, "_cond_bias", loc), what="_cond_bias", loc=loc)
    threshold = _number(_lookup(scope, cond.args[1], loc), what=cond.args[1], loc=loc)
    probe = f"{name}.cond"
    out.apps.append(
        {
            "name": probe,
            "op": "linear_probe",
            "slot": cond.submodule,
            "layers": [cond.layers[0]],
            "weights": out.save(f"{probe}.weights.pt", weights),
            "bias": out.save(f"{probe}.bias.pt", bias.reshape(-1)),
            "source": f"{loc.file}:{loc.line}",
        }
    )
    return {
        "probe": probe,
        "layer": cond.layers[0],
        "cls": 0,
        "compare": "bigger_than",
        "threshold": threshold,
    }


def _lower_statement(
    stmt: Statement, name: str, scope: dict[str, Any], out: _Lowered
) -> None:
    loc = stmt.loc
    base = {
        "name": name,
        "slot": stmt.submodule,
        "layers": _layers(stmt.layers, stmt.all_layers),
        "source": f"{loc.file}:{loc.line}",
    }
    if stmt.op == OpKind.READ:
        if stmt.cond is not None:
            raise XmixError(loc, "a read cannot have a condition")
        if stmt.instance_expr is None:
            raise XmixError(loc, "m.read needs a LinearProbe built in the preamble")
        obj = _lookup(scope, stmt.instance_expr, loc)
        if not isinstance(obj, _Recorded) or obj.kind != "LinearProbe":
            raise XmixError(loc, f"read op '{stmt.op_name}' {_STEP_4B}")
        weights = _tensor(obj.args["weights"], what="weights", loc=loc)
        bias = _tensor(obj.args["bias"], what="bias", loc=loc)
        out.apps.append(
            {
                **base,
                "op": "linear_probe",
                "weights": out.save(f"{name}.weights.pt", weights),
                "bias": out.save(f"{name}.bias.pt", bias),
            }
        )
        return
    vector, coeff = _write_vector(stmt, scope)
    app = {
        **base,
        "op": "add_vector",
        "vector": out.save(f"{name}.vector.pt", vector),
        "coeff": coeff,
    }
    if stmt.cond is not None:
        app["cond"] = _cond(stmt, name, scope, out)
    out.apps.append(app)


def compile_files(
    paths: list[str],
    *,
    out_dir: str,
    hidden_size: int,
    vocab_size: int,
    dtype: str,
    defines: Optional[dict[str, Any]] = None,
) -> str:
    """Compile ``paths`` into ``out_dir``; returns the path of the apps file."""
    out = _Lowered()
    for path in paths:
        parsed = parse_and_validate(path)
        scope = _scope(
            hidden_size=hidden_size, vocab_size=vocab_size, dtype=_DTYPES[dtype]
        )
        scope.update(defines or {})
        _run_preamble(path, scope)
        stem = os.path.splitext(os.path.basename(path))[0]
        many = len(parsed.statements) > 1
        for i, stmt in enumerate(parsed.statements):
            _lower_statement(stmt, f"{stem}.{i}" if many else stem, scope, out)
    os.makedirs(out_dir, exist_ok=True)
    out_dir = os.path.abspath(out_dir)
    for file_name, tensor in out.tensors.items():
        torch.save(tensor, os.path.join(out_dir, file_name))
    for app in out.apps:
        for key in ("vector", "weights", "bias"):
            if key in app:
                app[key] = os.path.join(out_dir, app[key])
    apps_path = os.path.join(out_dir, "apps.json")
    with open(apps_path, "w") as f:
        json.dump({"dtype": dtype, "apps": out.apps}, f, indent=1)
        f.write("\n")
    load_xmix_apps(apps_path)  # the server's own checks, now rather than at launch
    return apps_path


def _parse_define(text: str) -> tuple[str, Any]:
    name, sep, value = text.partition("=")
    if not sep or not name.isidentifier():
        raise argparse.ArgumentTypeError(f"--define wants NAME=VALUE, got {text!r}")
    try:
        return name, float(value)
    except ValueError:
        return name, torch.load(value, map_location="cpu", weights_only=True)


def _model_sizes(model_path: str, dtype: str) -> tuple[int, int, str]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path).get_text_config()
    if dtype == "auto":
        dtype = str(config.torch_dtype).removeprefix("torch.")
    return config.hidden_size, config.vocab_size, dtype


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sglang.srt.xmix.compile", description=__doc__.split("\n")[0]
    )
    parser.add_argument("paths", nargs="+", help=".xmix files")
    parser.add_argument("-o", "--out-dir", required=True)
    parser.add_argument(
        "--model-path", required=True, help="for hidden_size and vocab_size"
    )
    parser.add_argument(
        "--dtype", default="auto", choices=["auto", *_DTYPES], help="the serving dtype"
    )
    parser.add_argument(
        "--define",
        type=_parse_define,
        action="append",
        default=[],
        metavar="NAME=VALUE",
    )
    args = parser.parse_args(argv)
    hidden_size, vocab_size, dtype = _model_sizes(args.model_path, args.dtype)
    try:
        path = compile_files(
            args.paths,
            out_dir=args.out_dir,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            dtype=dtype,
            defines=dict(args.define),
        )
    except (XmixError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
