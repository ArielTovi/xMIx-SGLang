"""Check B of PLAN.md: the step-4b programs served, against PyTorch.

    check_b.py build        # tensors, t_c, programs, compile (GPU for t_c)
    check_b.py serve RUN    # XMIX_CHECK_GPU / XMIX_CHECK_PORT pick the GPU
    check_b.py score
"""

import json
import os
import sys

import torch

from common4b import (
    COMPILED,
    EOL,
    Q2_COND_LAYER,
    RESULTS,
    RUNS,
    T_C_JSON,
    build,
    generate,
    load_hf,
    prompt_ids,
    reference,
    server,
    tensors,
)

OUT = os.path.join(RESULTS, "check_b")
GEN = 48
GROUPS = [["q5"], ["q1", "q5"], ["q2", "q2.cond", "q5"], ["q3", "q5"], ["q4", "q5"],
          ["q1", "q3", "q4", "q5"]]
MEAN_LIMIT, MAX_LIMIT, MARGIN, EFFECT_RATIO = 0.005, 0.05, 0.005, 3.0
FIRST_WRITE_LAYER = {1: 0, 2: 15, 3: 13, 4: 15, 5: 0}


def serve(run):
    ids = prompt_ids()
    reqs = [(i // len(GROUPS), GROUPS[i % len(GROUPS)]) for i in range(len(GROUPS) * len(ids))]
    with server(apps_json=os.path.join(COMPILED, "apps.json"), log_path=f"{OUT}/server_{run}.log",
                extra=RUNS[run]):
        out = generate(input_ids=[ids[k] for k, _ in reqs], xmix_apps=[g for _, g in reqs],
                       max_new_tokens=GEN, ignore_eos=True)
    raw = [{"prompt": k, "group": i % len(GROUPS), "gen": gen, "meta": meta}
           for i, ((k, _g), (gen, _lp, meta)) in enumerate(zip(reqs, out))]
    json.dump(raw, open(f"{OUT}/raw_{run}.json", "w"))


def score_run(model, t, t_c, ids, raw):
    shapes_ok, diffs, effect = True, {}, {}
    on, disagree, near = [], 0, 0
    eol = {g: {"prefill": 0, "decode": 0} for g in (4, 5)}
    for r in raw:
        g, prompt, gen, meta = r["group"], ids[r["prompt"]], r["gen"], r["meta"]
        tokens = prompt + gen[:-1]
        n = len(prompt) + GEN - 1
        got = {a: torch.tensor(meta["xmix_read:" + a], device="cuda").float()
               for a in GROUPS[g] if a in ("q5", "q2.cond")}
        shapes_ok &= tuple(got["q5"].shape) == (24, n, 1)
        gate = None
        if g == 2:
            shapes_ok &= tuple(got["q2.cond"].shape) == (1, n, 1)
            gate = got["q2.cond"][0, :, 0] > torch.tensor(t_c, dtype=torch.float32)
            on.append(gate.cpu())
        if g in eol:
            eol[g]["prefill"] += sum(i in EOL for i in prompt)
            eol[g]["decode"] += sum(i in EOL for i in gen[:-1])
        writes = [a for a in GROUPS[g] if a in ("q1", "q2", "q3", "q4")]
        ref = reference(model, t, tokens, writes=writes, cos_gate=gate)
        if g == 2:
            own = ref["q2.cond"][0, :, 0]
            is_near = (own - t_c).abs() < MARGIN
            near += int(is_near.sum())
            disagree += int(((own > t_c) != gate)[~is_near].sum())
        for a, v in got.items():
            diffs.setdefault(f"g{g}:{a}", []).append((v - ref[a]).abs().flatten())
        if g in FIRST_WRITE_LAYER:
            lo = FIRST_WRITE_LAYER[g]
            plain = reference(model, t, tokens)["q5"]
            e = effect.setdefault(f"g{g}", {"vs_unsteered": [], "vs_steered": []})
            e["vs_unsteered"].append((got["q5"][lo:] - plain[lo:]).abs().flatten())
            e["vs_steered"].append((got["q5"][lo:] - ref["q5"][lo:]).abs().flatten())
    groups = {k: {"mean": float(torch.cat(v).mean()), "max": float(torch.cat(v).max())}
              for k, v in sorted(diffs.items())}
    eff = {k: {m: float(torch.cat(v[m]).mean()) for m in v} for k, v in effect.items()}
    for v in eff.values():
        v["ratio"] = v["vs_unsteered"] / max(v["vs_steered"], 1e-12)
    on_frac = float(torch.cat(on).float().mean())
    res = {"groups": groups, "gate_on_fraction": on_frac, "tokens_near_threshold": near,
           "gate_disagreements_outside_margin": disagree, "eol_rows": eol, "effect": eff}
    b2 = all(v["mean"] <= MEAN_LIMIT and v["max"] <= MAX_LIMIT for v in groups.values())
    res["verdict"] = {
        "B1": shapes_ok,
        "B2": b2,
        "B3": 0.2 <= on_frac <= 0.8 and disagree == 0,
        "B4": eol[4]["prefill"] == 24 and eol[4]["decode"] >= 10 and b2,
        "B5": len(eff) == 5 and all(v["ratio"] >= EFFECT_RATIO for v in eff.values()),
    }
    return res


def score():
    ids = prompt_ids()
    _tok, model = load_hf()
    t = tensors()
    t_c = json.load(open(T_C_JSON))["t_c"]
    res = {"t_c": t_c}
    for run in RUNS:
        res[run] = score_run(model, t, t_c, ids, json.load(open(f"{OUT}/raw_{run}.json")))
        print(run, res[run]["verdict"])
        print("  ", {k: v for k, v in res[run].items() if k != "verdict"})
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"build": build, "serve": lambda: serve(sys.argv[2]), "score": score}[sys.argv[1]]()
