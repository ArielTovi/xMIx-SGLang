"""Check F of PLAN.md: our parser against xMIx's, on its examples and broken variants."""

import dataclasses
import enum
import glob
import importlib
import json
import os
import sys
import tempfile
import types
import warnings

import msgspec

from sglang.srt.xmix.dsl import parser as ours

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "check_f")
XMIX = os.path.expanduser("~/xMIx/vllm/activations_extractor")
EXAMPLES = sorted(glob.glob(os.path.join(XMIX, "applications", "xmix_examples", "*.xmix")))
STEER = ('m.write(SteeringVector(arg1).run).layers([23,24,25]).submodule("attention.post")'
         '.cond(LinearProbe.biggerThan(cond_arg1,cond_arg2).layer([18]).submodule("mlp.post"))')
BROKEN = {
    "unknown_op": STEER.replace("SteeringVector(", "SteerVector("),
    "unknown_submodule": STEER.replace('"attention.post"', '"attention.pre"'),
    "literal_argument": STEER.replace("SteeringVector(arg1)", "SteeringVector(3)"),
    "missing_layers": STEER.replace(".layers([23,24,25])", ""),
    "missing_submodule": STEER.replace('.submodule("attention.post")', ""),
    "bad_slice": STEER.replace(".layers([23,24,25])", ".layer[25:23]"),
    "unknown_compare": STEER.replace("biggerThan", "smallerThan"),
    "all_layers_in_cond": STEER.replace(".layer([18])", '.layer("all")'),
}


def load_theirs():
    """xMIx's parser from its path; stub packages keep vLLM itself out."""
    for name, path in (("vllm", None), ("vllm.activations_extractor", XMIX),
                       ("vllm.activations_extractor.xmix", os.path.join(XMIX, "xmix"))):
        mod = types.ModuleType(name)
        mod.__path__ = [path] if path else []
        sys.modules[name] = mod
    return importlib.import_module("vllm.activations_extractor.xmix.parser")


def plain(obj):
    """Both IRs as plain JSON values: field names and values only."""
    if dataclasses.is_dataclass(obj):
        return {f.name: plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, msgspec.Struct):
        return {f: plain(getattr(obj, f)) for f in obj.__struct_fields__}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [plain(x) for x in obj]
    return obj


def outcome(mod, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # xMIx warns that biggerThan has no bridge
        try:
            return {"ir": plain(mod.parse_and_validate(path))}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}


def main():
    os.makedirs(OUT, exist_ok=True)
    theirs = load_theirs()
    res = {"examples": {}, "broken": {}}
    for path in EXAMPLES:
        a, b = outcome(theirs, path), outcome(ours, path)
        res["examples"][os.path.basename(path)] = {"equal": a == b, "theirs_error": a.get("error"),
                                                   "ours_error": b.get("error")}
    with tempfile.TemporaryDirectory() as d:
        for name, text in BROKEN.items():
            path = os.path.join(d, f"{name}.xmix")
            with open(path, "w") as f:
                f.write(text + "\n")
            a, b = outcome(theirs, path), outcome(ours, path)
            res["broken"][name] = {"equal": a == b, "theirs": a.get("error"),
                                   "ours": b.get("error")}
    res["F1"] = all(v["equal"] and v["theirs_error"] is None for v in res["examples"].values())
    res["F2"] = all(v["equal"] and v["theirs"] is not None for v in res["broken"].values())
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
