"""PLAN.md: add_vector_masked against xMIx's SteeringVectorAdder, one vector."""

import importlib.util
import itertools
import json
import os
import sys
import types

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.interp.add_vector import add_vector_masked

HERE = os.path.dirname(os.path.abspath(__file__))
XMIX_FILE = os.path.expanduser("~/xMIx/vllm/activations_extractor/write_activations.py")
MAX_TOKENS = 512
BIT = 5
ROWS = (1, 7, 64, 300, 512)
HIDDEN = (896, 1000, 4096)
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
COEFFS = (0.16107360124588013, 2.086589050292969, -1.5)
STEERED = ("all", "none", "half")


def load_xmix():
    # vLLM is not installed here; this file only needs triton and tl from it.
    stub = types.ModuleType("vllm.triton_utils")
    stub.triton, stub.tl = triton, tl
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules["vllm.triton_utils"] = stub
    spec = importlib.util.spec_from_file_location("xmix_write_activations", XMIX_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ulp_key(t):
    # Monotonic integer per float: ulp distance is a difference of keys.
    ity, sign = (torch.int32, 0x7FFFFFFF) if t.dtype == torch.float32 else (torch.int16, 0x7FFF)
    bits = t.contiguous().view(ity).to(torch.int64)
    mag = bits & sign
    return torch.where(bits < 0, -mag, mag)


def ulps(a, b):
    return (ulp_key(a) - ulp_key(b)).abs()


def xmix_adder(xw, vec, coeff, steer, dev):
    r = vec[None].clone()
    scales = torch.zeros(MAX_TOKENS, 1, dtype=torch.float32, device=dev)
    scales[:, 0] = coeff
    adder = xw.SteeringVectorAdder(
        r,
        scales,
        torch.zeros(MAX_TOKENS, 1, dtype=torch.int32, device=dev),
        torch.ones(MAX_TOKENS, dtype=torch.int32, device=dev),
    )
    adder.input_map.data[: steer.numel()] = steer.to(torch.int32)
    return adder


def one_case(xw, rows, hidden, dtype, coeff, steered, gen, dev):
    x = torch.randn(rows, hidden, generator=gen, device="cpu").to(dev, dtype)
    vec = torch.randn(hidden, generator=gen, device="cpu").to(dev)
    if steered == "all":
        steer = torch.ones(rows, dtype=torch.bool)
    elif steered == "none":
        steer = torch.zeros(rows, dtype=torch.bool)
    else:
        steer = torch.rand(rows, generator=gen) < 0.5
    steer = steer.to(dev)

    adder = xmix_adder(xw, vec, coeff, steer, dev)
    n_valid = torch.tensor([rows], dtype=torch.int32, device=dev)
    theirs = adder(x.clone(), n_valid)

    mask = torch.where(steer, 1 << BIT, 0).to(torch.int64)
    ours = add_vector_masked(
        x.clone(), vec, torch.tensor([coeff], dtype=torch.float32, device=dev), mask=mask, bit=BIT
    )
    torch.cuda.synchronize()

    ref = (x.double() + coeff * vec.double()).to(dtype)
    ref = torch.where(steer[:, None], ref, x)
    off = ~steer
    pair = ulps(ours[steer], theirs[steer])
    return {
        "P1": bool(torch.equal(ours[off], x[off]) and torch.equal(theirs[off], x[off])),
        "ours_vs_xmix_max_ulp": int(pair.max()) if pair.numel() else 0,
        "ours_vs_xmix_1ulp": int((pair == 1).sum()),
        "ours_vs_ref_max_ulp": int(ulps(ours, ref).max()),
        "xmix_vs_ref_max_ulp": int(ulps(theirs, ref).max()),
        "steered_rows": int(steer.sum()),
    }


def main():
    dev = torch.device("cuda")
    xw = load_xmix()
    gen = torch.Generator().manual_seed(0)
    cases = []
    for rows, hidden, dtype, coeff, steered in itertools.product(ROWS, HIDDEN, DTYPES, COEFFS, STEERED):
        r = one_case(xw, rows, hidden, dtype, coeff, steered, gen, dev)
        cases.append({"rows": rows, "hidden": hidden, "dtype": str(dtype), "coeff": coeff,
                      "steered": steered, **r})
    res = {
        "cases": len(cases),
        "P1": all(c["P1"] for c in cases),
        "P2_bit_identical": all(c["ours_vs_xmix_max_ulp"] == 0 for c in cases),
        "P2": all(c["ours_vs_xmix_max_ulp"] <= 1 for c in cases),
        "P2_elements_1ulp": sum(c["ours_vs_xmix_1ulp"] for c in cases),
        "P3": all(c["ours_vs_ref_max_ulp"] <= 1 and c["xmix_vs_ref_max_ulp"] <= 1 for c in cases),
        "P3_max_ulp_ours": max(c["ours_vs_ref_max_ulp"] for c in cases),
        "P3_max_ulp_xmix": max(c["xmix_vs_ref_max_ulp"] for c in cases),
        "steered_rows_total": sum(c["steered_rows"] for c in cases),
    }
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "results.json"), "w") as f:
        json.dump({**res, "per_case": cases}, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
