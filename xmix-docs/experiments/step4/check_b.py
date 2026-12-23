"""Check B of PLAN.md: compiled programs served, against PyTorch.

    check_b.py build        # tensors, programs, compile
    check_b.py serve RUN    # XMIX_CHECK_GPU / XMIX_CHECK_PORT pick the GPU
    check_b.py score
"""

import contextlib
import json
import os
import sys

import torch

from common4 import (
    COMPILED,
    P1_LAYERS,
    P2_INDICES,
    P2_LAYERS,
    P2_N,
    P2_SCALES,
    P3_COEFF,
    P3_LAYERS,
    PROMPTS,
    RESULTS,
    RUNS,
    T,
    TENSORS,
    build,
    chat_ids,
    generate,
    load_hf,
    server,
)

OUT = os.path.join(RESULTS, "check_b")
GEN = 16
GROUPS = [["p4"], ["p1", "p1.cond", "p4"], ["p2", "p4"], ["p3", "p4"]]
MEAN_LIMIT, MAX_LIMIT, MARGIN, EFFECT_MIN = 0.005, 0.05, 0.01, 0.02
FIRST_WRITE_LAYER = {1: P1_LAYERS[0], 2: P2_LAYERS[0], 3: P3_LAYERS[0]}


def prompt_ids():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return [chat_ids(tok, p) for p in PROMPTS]


def serve(run):
    ids = prompt_ids()
    reqs = [(i // 4, GROUPS[i % 4]) for i in range(4 * len(ids))]
    with server(apps_json=os.path.join(COMPILED, "apps.json"), log_path=f"{OUT}/server_{run}.log",
                extra=RUNS[run]):
        out = generate(input_ids=[ids[k] for k, _ in reqs], xmix_apps=[g for _, g in reqs],
                       max_new_tokens=GEN, ignore_eos=True)
    raw = [{"prompt": k, "group": i % 4, "gen": gen, "meta": meta}
           for i, ((k, _g), (gen, _lp, meta)) in enumerate(zip(reqs, out))]
    json.dump(raw, open(f"{OUT}/raw_{run}.json", "w"))


def tensors():
    t = {n: torch.load(os.path.join(TENSORS, f"{n}.pt")).float().cuda()
         for n in ("lib", "v1", "cond_w", "cond_b", "probe_w", "probe_b")}
    lib = t["lib"]
    # xMIx's formulas, written from its class definitions, not from the compiler.
    t["delta1"] = lib.sum(0)
    t["delta2"] = sum(P2_SCALES[v] * lib[P2_INDICES[v]] for v in range(P2_N))
    t["delta3"] = P3_COEFF * t["v1"]
    return t


@contextlib.contextmanager
def reference_hooks(model, t, *, group, gate):
    rec = {"p4": {}, "p1.cond": {}}
    handles = []

    def read_p4(i):
        def fn(_m, _i, out):
            rec["p4"][i] = torch.sigmoid(out.float() @ t["probe_w"].T + t["probe_b"])[0]
        return fn

    def read_cond(_m, _i, out):
        rec["p1.cond"][14] = torch.sigmoid(out.float() @ t["cond_w"][:, None] + t["cond_b"])[0]

    def write(delta, rows=None):
        def fn(_m, _i, out):
            steered = (out.float() + delta).to(out.dtype)
            return steered if rows is None else torch.where(rows[None, :, None], steered, out)
        return fn

    for i, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.register_forward_hook(read_p4(i)))
        if i == 14:
            handles.append(layer.self_attn.o_proj.register_forward_hook(read_cond))
        if group == 1 and i in P1_LAYERS and gate is not None:
            handles.append(layer.self_attn.o_proj.register_forward_hook(write(t["delta1"], gate)))
        if group == 2 and i in P2_LAYERS:
            handles.append(layer.mlp.register_forward_hook(write(t["delta2"])))
        if group == 3 and i in P3_LAYERS:
            handles.append(layer.post_attention_layernorm.register_forward_hook(write(t["delta3"])))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def reference(model, t, ids, *, group, gate=None):
    with reference_hooks(model, t, group=group, gate=gate) as rec:
        model(torch.tensor([ids], device="cuda"))
    return {k: torch.stack([v[i] for i in sorted(v)]) for k, v in rec.items()}


def score_run(model, t, ids, raw):
    shapes_ok, diffs, effect = True, {}, {}
    on, disagree, near = [], 0, 0
    for r in raw:
        g, prompt, gen, meta = r["group"], ids[r["prompt"]], r["gen"], r["meta"]
        tokens = prompt + gen[:-1]
        n = len(prompt) + GEN - 1
        got = {a: torch.tensor(meta["xmix_read:" + a], device="cuda").float()
               for a in GROUPS[g] if a in ("p4", "p1.cond")}
        shapes_ok &= tuple(got["p4"].shape) == (24, n, 1)
        gate = None
        if g == 1:
            shapes_ok &= tuple(got["p1.cond"].shape) == (1, n, 1)
            gate = got["p1.cond"][0, :, 0] > torch.tensor(T, dtype=torch.float32)
            on.append(gate.cpu())
            own = reference(model, t, tokens, group=0)["p1.cond"][0, :, 0]
            is_near = (own - T).abs() < MARGIN
            near += int(is_near.sum())
            disagree += int(((own > T) != gate)[~is_near].sum())
        ref = reference(model, t, tokens, group=g, gate=gate)
        for a, v in got.items():
            diffs.setdefault(f"g{g}:{a}", []).append((v - ref[a]).abs().flatten())
        if g in FIRST_WRITE_LAYER:
            plain = reference(model, t, tokens, group=0)["p4"]
            lo = FIRST_WRITE_LAYER[g]
            effect.setdefault(f"g{g}", []).append((got["p4"][lo:] - plain[lo:]).abs().flatten())
    groups = {k: {"mean": float(torch.cat(v).mean()), "max": float(torch.cat(v).max())}
              for k, v in sorted(diffs.items())}
    eff = {k: float(torch.cat(v).mean()) for k, v in effect.items()}
    on_frac = float(torch.cat(on).float().mean())
    res = {"groups": groups, "gate_on_fraction": on_frac, "tokens_near_threshold": near,
           "gate_disagreements_outside_margin": disagree, "effect_mean_vs_unsteered": eff}
    res["verdict"] = {
        "B1": shapes_ok,
        "B2": all(v["mean"] <= MEAN_LIMIT and v["max"] <= MAX_LIMIT for v in groups.values()),
        "B3": 0.2 <= on_frac <= 0.8 and disagree == 0,
        "B4": all(v >= EFFECT_MIN for v in eff.values()) and len(eff) == 3,
    }
    return res


def score():
    ids = prompt_ids()
    _tok, model = load_hf()
    t = tensors()
    res = {}
    for run in RUNS:
        res[run] = score_run(model, t, ids, json.load(open(f"{OUT}/raw_{run}.json")))
        print(run, res[run]["verdict"])
        print("  ", {k: v for k, v in res[run].items() if k != "verdict"})
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"build": build, "serve": lambda: serve(sys.argv[2]), "score": score}[sys.argv[1]]()
