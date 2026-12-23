"""Check C of PLAN.md: compiled apps against xMIx's own classes, on the GPU."""

import importlib.util
import itertools
import json
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "xmix_parity"))
from check import load_xmix, ulps  # noqa: E402  xMIx's write_activations.py, by path

from sglang.srt.xmix.apps import AddVector, LinearProbe  # noqa: E402
from sglang.srt.xmix.compile import compile_files  # noqa: E402

OUT = os.path.join(HERE, "results", "check_c")
READ_FILE = os.path.expanduser("~/xMIx/vllm/activations_extractor/read_activations.py")
ROWS = (1, 7, 128)
DTYPES = (torch.float16, torch.bfloat16)
HIDDEN = 896
MAX_TOKENS = 2048
DEV = torch.device("cuda")


def load_reads():
    spec = importlib.util.spec_from_file_location("xmix_read_activations", READ_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compiled(program, defines, dtype):
    """Compile one statement; returns its apps.json entry with tensors loaded."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.xmix")
        with open(path, "w") as f:
            f.write(program)
        apps = compile_files([path], out_dir=os.path.join(d, "out"), hidden_size=HIDDEN,
                             vocab_size=151936, dtype=str(dtype).removeprefix("torch."),
                             defines=defines)
        app = json.load(open(apps))["apps"][0]
        for key in ("vector", "weights", "bias"):
            if key in app:
                app[key] = torch.load(app[key], weights_only=True)
    return app


def ours_add(app, x):
    hook = AddVector(vector=app["vector"], coeff=app["coeff"], bit=0,
                     mask=torch.full((x.shape[0],), -1, dtype=torch.int64, device=DEV), device=DEV)
    return hook(x.clone(), None)


def stats(name, cases):
    worst = max(c["max_ulp"] for c in cases)
    return {"op": name, "cases": len(cases), "max_ulp": worst,
            "bit_identical_cases": sum(c["max_ulp"] == 0 for c in cases),
            "elements_off_by_1ulp": sum(c["n_1ulp"] for c in cases)}


def adder_cases(xw, gen):
    out = {"n<=2": [], "n>=3": []}
    for rows, dtype, n in itertools.product(ROWS, DTYPES, (1, 2, 3, 4)):
        lib = torch.randn(4, HIDDEN, generator=gen).to(dtype)
        scales = torch.randn(4, generator=gen).to(dtype)
        idx = torch.randperm(4, generator=gen).to(torch.int32)
        x = torch.randn(rows, HIDDEN, generator=gen).to(DEV, dtype)
        app = compiled("self.a = SteeringVectorAdder(r=lib, scales=s, vec_indices=i, n_vecs_per_token=n)\n"
                       'm.write(self.a.run).layer([0]).submodule("mlp.post")\n',
                       {"lib": lib, "s": scales.repeat(MAX_TOKENS, 1), "i": idx.repeat(MAX_TOKENS, 1),
                        "n": torch.full((MAX_TOKENS,), n, dtype=torch.int32)}, dtype)
        theirs_obj = xw.SteeringVectorAdder(lib.to(DEV), scales.repeat(MAX_TOKENS, 1).to(DEV),
                                            idx.repeat(MAX_TOKENS, 1).to(DEV),
                                            torch.full((MAX_TOKENS,), n, dtype=torch.int32, device=DEV))
        theirs_obj.input_map.data.fill_(1)
        theirs = theirs_obj(x.clone(), torch.tensor([rows], dtype=torch.int32, device=DEV))
        d = ulps(ours_add(app, x), theirs)
        out["n<=2" if n <= 2 else "n>=3"].append({"max_ulp": int(d.max()), "n_1ulp": int((d == 1).sum())})
    return out


def scaled_cases(xw, gen):
    cases = []
    for rows, dtype, coeff in itertools.product(ROWS, DTYPES, (1.5, 0.1, -2.3)):
        r = torch.randn(HIDDEN, generator=gen).to(dtype)
        x = torch.randn(rows, HIDDEN, generator=gen).to(DEV, dtype)
        app = compiled("self.k = SteeringVectorScaledAdder(r=r, coeff=c, max_tokens=2048)\n"
                       'm.write(self.k.run).layer([0]).submodule("mlp.post")\n',
                       {"r": r, "c": torch.tensor([coeff], dtype=dtype)}, dtype)
        theirs = xw.SteeringVectorScaledAdder(r.to(DEV), torch.tensor([coeff], dtype=dtype, device=DEV),
                                              MAX_TOKENS)(x.clone())
        d = ulps(ours_add(app, x), theirs)
        cases.append({"max_ulp": int(d.max()), "n_1ulp": int((d == 1).sum())})
    return cases


def probe_cases(xr, gen):
    cases = []
    for rows, dtype, classes in itertools.product(ROWS, DTYPES, (1, 3)):
        w = torch.randn(classes, HIDDEN, generator=gen).to(dtype)
        b = torch.randn(classes, generator=gen).to(dtype)
        x = torch.randn(rows, HIDDEN, generator=gen).to(DEV, dtype)
        app = compiled("self.p = LinearProbe(weights=w, bias=b)\n"
                       'm.read(self.p.run).layer([0]).submodule("mlp.post")\n', {"w": w, "b": b}, dtype)
        buf = torch.zeros(MAX_TOKENS, classes, dtype=dtype, device=DEV)
        LinearProbe(weights=app["weights"].to(DEV, dtype), bias=app["bias"].to(DEV, dtype), out=buf)(x, None)
        theirs = xr.LinearProbe(w.to(DEV), b.to(DEV), MAX_TOKENS)(x)
        d = ulps(buf[:rows], theirs)
        cases.append({"max_ulp": int(d.max()), "n_1ulp": int((d == 1).sum())})
    return cases


def main():
    os.makedirs(OUT, exist_ok=True)
    xw, xr = load_xmix(), load_reads()
    gen = torch.Generator().manual_seed(4)
    adder = adder_cases(xw, gen)
    res = {
        "adder_n<=2": stats("SteeringVectorAdder, 1-2 vectors", adder["n<=2"]),
        "adder_n>=3": stats("SteeringVectorAdder, 3-4 vectors", adder["n>=3"]),
        "scaled": stats("SteeringVectorScaledAdder", scaled_cases(xw, gen)),
        "probe": stats("LinearProbe", probe_cases(xr, gen)),
    }
    res["C1"] = res["adder_n<=2"]["max_ulp"] == 0 and res["adder_n>=3"]["max_ulp"] <= 1
    res["C2"] = res["scaled"]["max_ulp"] <= 2
    res["C3"] = res["probe"]["max_ulp"] == 0
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
