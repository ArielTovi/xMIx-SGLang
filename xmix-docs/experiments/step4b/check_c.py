"""Check C of PLAN.md: step 4b's kernels against xMIx's own classes, on the GPU.

    CUDA_VISIBLE_DEVICES=2 check_c.py
"""

import importlib.util
import itertools
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "xmix_parity"))
from check import load_xmix, ulps  # noqa: E402  stubs vllm.triton_utils

from sglang.srt.xmix import install  # noqa: E402
from sglang.srt.xmix.apps import AddVector, Gate  # noqa: E402
from sglang.srt.xmix.compile import _summed  # noqa: E402
from sglang.srt.xmix.config import LinearSpec, ProjectOutSpec  # noqa: E402
from sglang.srt.xmix.dsl.eol import EOL_TENSOR  # noqa: E402
from sglang.srt.xmix.slots import XmixTokenMask  # noqa: E402

XMIX = os.path.expanduser("~/xMIx/vllm/activations_extractor")
OUT = os.path.join(HERE, "results", "check_c.json")
ROWS = (1, 7, 128)
DTYPES = (torch.float16, torch.bfloat16)
MAX_TOKENS = 2048
VOCAB = 151936
DEV = torch.device("cuda")
TMP = tempfile.mkdtemp()


def load_cond():
    spec = importlib.util.spec_from_file_location(
        "xmix_cond_kernels", os.path.join(XMIX, "cond_kernels.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def saved(name, t):
    path = os.path.join(TMP, f"{name}.pt")
    torch.save(t.cpu(), path)
    return path


def pattern(rows, kind, gen):
    if kind == "all":
        return torch.ones(rows, dtype=torch.bool)
    return torch.rand(rows, generator=gen) < 0.5


def our_mask(on):
    # Bit 0 set on the rows that are on; padded past the rows like the server's.
    m = torch.zeros(MAX_TOKENS, dtype=torch.int64)
    m[: on.numel()] = on.long()
    return m.to(DEV)


def xmix_flags(on):
    f = torch.zeros(MAX_TOKENS, dtype=torch.int32)
    f[: on.numel()] = on.int()
    return f.to(DEV)


def ours_hook(spec, dtype, mask, gate=None):
    return install._write_hook(spec=spec, bit=0, mask=mask, device=DEV, dtype=dtype,
                               gate=gate)


def diff(ours, theirs, x_in, on):
    d = ulps(ours, theirs)
    return {"max_ulp": int(d.max()), "n_off_by_ulp": int((d > 0).sum()),
            "off_rows_unchanged": bool(torch.equal(ours[~on.to(DEV)], x_in[~on.to(DEV)]))
            and bool(torch.equal(theirs[~on.to(DEV)], x_in[~on.to(DEV)]))}


def c1(xw, gen, hidden):
    cases = []
    for rows, dtype, kind in itertools.product(ROWS, DTYPES, ("all", "mixed")):
        r = (4 * torch.randn(hidden, generator=gen)).to(dtype)
        x = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        on = pattern(rows, kind, gen)
        theirs = xw.SteeringVectorDotSubtractNormalized(
            hidden, MAX_TOKENS, r.to(DEV), xmix_flags(on), dtype, DEV)
        t = theirs(x.clone(), None, None)
        spec = ProjectOutSpec(name="q", slot="mlp.post", layers=[0], vector=saved("r", r))
        o = ours_hook(spec, dtype, our_mask(on))(x.clone(), None)
        cases.append({"rows": rows, "dtype": str(dtype), "pattern": kind, **diff(o, t, x, on)})
    return cases


def c2(xw, gen):
    cases = []
    hidden = 896
    for rows, dtype, kind in itertools.product(ROWS, DTYPES, ("all", "mixed")):
        w = (torch.randn(hidden, hidden, generator=gen) / hidden**0.5).to(dtype)
        b = torch.randn(hidden, generator=gen).to(dtype)
        x = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        on = pattern(rows, kind, gen)
        theirs = xw.SteeringLinear(w.to(DEV), b.to(DEV), xmix_flags(on), MAX_TOKENS)
        # xMIx itself never sets these; without them it writes no row.
        theirs.token_indices.data[:rows] = torch.arange(rows, dtype=torch.int32, device=DEV)
        theirs.n_valid_buf.data.fill_(rows)
        t = theirs(x.clone())
        spec = LinearSpec(name="q", slot="mlp.post", layers=[0], weight=saved("w", w),
                          bias=saved("b", b))
        o = ours_hook(spec, dtype, our_mask(on))(x.clone(), None)
        cases.append({"rows": rows, "dtype": str(dtype), "pattern": kind, **diff(o, t, x, on)})
    return cases


def our_cos(p, dtype, rows):
    hooks, buffer = install._cos_sims(
        spec=SimpleNamespace(name="c", projector=saved("p", p)), num_layers=1,
        max_num_tokens=MAX_TOKENS, device=DEV, dtype=dtype)
    return hooks[0], buffer[0, :, 0]


def c3(cond, gen):
    cases = []
    hidden = 896
    for rows, dtype in itertools.product(ROWS, DTYPES):
        p = torch.randn(hidden, hidden, generator=gen) / hidden**0.5
        x = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        hook, values = our_cos(p, dtype, rows)
        hook(x, None)
        ours = values[:rows].clone()
        t = float(ours.median())
        scorer = cond.CondProjCosSim(p.to(DEV), t, MAX_TOKENS)
        scorer.forward_backup(x)
        scorer(x)
        cases.append({
            "rows": rows, "dtype": str(dtype), "threshold": t,
            "values_bit_identical": bool(torch.equal(ours, scorer.out[:rows])),
            "max_ulp": int(ulps(ours, scorer.out[:rows]).max()),
            "flags_identical": bool(torch.equal((ours > t).int(), scorer.out_bool[:rows])),
            "flags_on": int((ours > t).sum()),
        })
    return cases


def token_gate(ids):
    mask = XmixTokenMask()
    mask.allocate(max_num_tokens=MAX_TOKENS, device=DEV)
    gate = install._token_gate(
        spec=SimpleNamespace(name="e", token_cond=SimpleNamespace(
            token_ids=saved("ids", torch.tensor(EOL_TENSOR)))),
        token_mask=mask)
    mask.stage(SimpleNamespace(xmix_mask=torch.ones(len(ids), dtype=torch.int64, device=DEV),
                               input_ids=ids))
    return gate


def mixed_ids(gen, n=128):
    eol = torch.tensor(EOL_TENSOR)
    ids = torch.randint(0, VOCAB, (n,), generator=gen)
    ids[0::4] = eol[torch.randint(0, len(eol), (len(ids[0::4]),), generator=gen)]
    ids[1::16] = -5
    ids[2::16] = VOCAB
    ids[3::16] = VOCAB + 1000
    return ids.to(DEV)


def c4(xw, gen):
    ids = mixed_ids(gen)
    det = xw.EOLTokenDetector(EOL_TENSOR, vocab_size=VOCAB, max_tokens=MAX_TOKENS, device="cuda")
    det(ids)
    gate = token_gate(ids)
    return {"ids": len(ids), "eol_rows": int(det.mask.sum()),
            "identical": bool(torch.equal(gate.values.int(), det.mask))}


def c5(xw, cond, gen):
    hidden, cases = 896, []
    for rows, dtype in itertools.product(ROWS, DTYPES):
        # CondProjCosSim -> DotSubtract
        p = torch.randn(hidden, hidden, generator=gen) / hidden**0.5
        r = torch.randn(hidden, generator=gen).to(dtype)
        x_cond = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        x = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        hook, values = our_cos(p, dtype, rows)
        hook(x_cond, None)
        t = float(values[:rows].median())
        steer = xw.SteeringVectorDotSubtractNormalized(
            hidden, MAX_TOKENS, r.to(DEV), torch.zeros(MAX_TOKENS, dtype=torch.int32, device=DEV),
            dtype, DEV)
        scorer = cond.CondProjCosSim(p.to(DEV), t, MAX_TOKENS)
        scorer.set_output_buffers(out_bool=[steer.vec_indices])
        scorer(x_cond)
        theirs = steer(x.clone(), None, None)
        gate = Gate(values=values, threshold=torch.tensor([t], device=DEV), compare="bigger_than")
        spec = ProjectOutSpec(name="q", slot="mlp.post", layers=[0], vector=saved("r", r))
        on = (values[:rows] > t).cpu()
        ours = ours_hook(spec, dtype, our_mask(torch.ones(rows, dtype=torch.bool)), gate)(
            x.clone(), None)
        cases.append({"chain": "cos_sim->project_out", "rows": rows, "dtype": str(dtype),
                      "gated_on": int(on.sum()), **diff(ours, theirs, x, on)})
        # EOLTokenDetector -> SteeringVectorAdder (2 vectors)
        lib = torch.randn(2, hidden, generator=gen).to(dtype)
        scales = torch.tensor([1.5, -0.75]).to(dtype)
        ids = mixed_ids(gen, rows)
        x = torch.randn(rows, hidden, generator=gen).to(DEV, dtype)
        adder = xw.SteeringVectorAdder(
            lib.to(DEV), scales.repeat(MAX_TOKENS, 1).to(DEV),
            torch.arange(2, dtype=torch.int32).repeat(MAX_TOKENS, 1).to(DEV),
            torch.full((MAX_TOKENS,), 2, dtype=torch.int32, device=DEV))
        det = xw.EOLTokenDetector(EOL_TENSOR, vocab_size=VOCAB, max_tokens=MAX_TOKENS,
                                  device="cuda")
        det.set_output_buffers([adder.input_map])
        det(ids)
        theirs = adder(x.clone(), torch.tensor([rows], dtype=torch.int32, device=DEV))
        gate = token_gate(ids)
        vector = _summed(lib, scales, torch.arange(2), 2, None)
        ours = AddVector(vector=vector, coeff=1.0, bit=0,
                         mask=our_mask(torch.ones(rows, dtype=torch.bool)), device=DEV,
                         gate=gate)(x.clone(), None)
        on = gate.values[:rows].bool().cpu()
        cases.append({"chain": "eol->adder", "rows": rows, "dtype": str(dtype),
                      "gated_on": int(on.sum()), **diff(ours, theirs, x, on)})
    return cases


def main():
    xw, cond = load_xmix(), load_cond()
    gen = torch.Generator().manual_seed(4)
    res = {"C1": c1(xw, gen, 896), "C1b": c1(xw, gen, 4096), "C2": c2(xw, gen),
           "C3": c3(cond, gen), "C4": c4(xw, gen), "C5": c5(xw, cond, gen)}
    verdict = {
        "C1": all(c["max_ulp"] == 0 and c["off_rows_unchanged"] for c in res["C1"]),
        "C1b": all(c["max_ulp"] <= 2 and c["off_rows_unchanged"] for c in res["C1b"]),
        "C2": all(c["max_ulp"] == 0 and c["off_rows_unchanged"] for c in res["C2"]),
        "C3": all(c["values_bit_identical"] and c["flags_identical"] for c in res["C3"]),
        "C4": res["C4"]["identical"],
        "C5": all(c["max_ulp"] == 0 and c["off_rows_unchanged"] for c in res["C5"]),
    }
    res["verdict"] = verdict
    res["C1b_elements_off"] = sum(c["n_off_by_ulp"] for c in res["C1b"])
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(verdict), "C1b elements off:", res["C1b_elements_off"])


if __name__ == "__main__":
    main()
