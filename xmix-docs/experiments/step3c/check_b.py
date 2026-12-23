"""Check B of PLAN.md: gated writes against PyTorch, in mixed batches.

    check_b.py prepare      # threshold t from the HF reference, then the apps file
    check_b.py serve RUN    # one server run (XMIX_CHECK_GPU / XMIX_CHECK_PORT pick the GPU)
    check_b.py score        # both runs against the reference
"""

import json
import os
import sys

import torch

from common3c import (
    APPS_JSON,
    GATE_CLS,
    HERE,
    PROBES,
    PROMPTS,
    RUNS,
    STEER_LAYERS,
    THRESHOLD_JSON,
    chat_ids,
    generate,
    load_hf,
    make_apps,
    reference,
    server,
    threshold,
)

OUT = os.path.join(HERE, "results", "check_b")
GEN = 16
GROUPS = [
    ["probe_b"],
    ["steer_if", "probe_b"],
    ["steer_if", "probe_a", "probe_b"],
    ["steer_always", "probe_b"],
]
MEAN_LIMIT, MAX_LIMIT, MARGIN, EFFECT_MIN = 0.005, 0.05, 0.01, 0.02


def prompt_ids():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return [chat_ids(tok, p) for p in PROMPTS]


def prepare():
    os.makedirs(OUT, exist_ok=True)
    _tok, model = load_hf()
    vals = []
    for ids in prompt_ids():
        _v, _g, p = reference(model, ids, gate="never", t=0.0)
        vals.append(p)
    t = float(torch.cat(vals).median())
    os.makedirs(os.path.dirname(THRESHOLD_JSON), exist_ok=True)
    json.dump({"threshold": t, "prompt_tokens": int(sum(v.numel() for v in vals))},
              open(THRESHOLD_JSON, "w"), indent=1)
    make_apps(t)
    print("threshold", t)


def serve(run):
    ids = prompt_ids()
    reqs = [(i // 4, GROUPS[i % 4]) for i in range(4 * len(ids))]
    with server(apps_json=APPS_JSON, log_path=f"{OUT}/server_{run}.log", extra=RUNS[run]):
        out = generate(input_ids=[ids[k] for k, _ in reqs], xmix_apps=[g for _, g in reqs],
                       max_new_tokens=GEN, ignore_eos=True)
    raw = [{"prompt": k, "group": i % 4, "gen": gen, "meta": meta}
           for i, ((k, _g), (gen, _lp, meta)) in enumerate(zip(reqs, out))]
    json.dump(raw, open(f"{OUT}/raw_{run}.json", "w"))


def dist(got, ref):
    return (got - ref).abs()


def score_run(model, ids, raw, t):
    tt = torch.tensor(t, dtype=torch.float32)
    shapes_ok, diffs, b5, effect = True, {}, [], {"never": [], "always": []}
    gate_on, mixed, disagree, near = [], 0, 0, 0
    for r in raw:
        g, prompt, gen, meta = r["group"], ids[r["prompt"]], r["gen"], r["meta"]
        tokens = prompt + gen[:-1]
        got = {p: torch.tensor(meta["xmix_read:" + p], device="cuda").float()
               for p in GROUPS[g] if p in PROBES}
        for p, v in got.items():
            layers, classes = len(PROBES[p][1]), PROBES[p][2]
            shapes_ok &= tuple(v.shape) == (layers, len(prompt) + GEN - 1, classes)
        if g == 0 or g == 3:
            ref, _gate, _p = reference(model, tokens, gate="never" if g == 0 else "always", t=t)
            diffs.setdefault(f"g{g}:probe_b", []).append(dist(got["probe_b"], ref["probe_b"]))
        elif g == 1:
            ref, _gate, p_ref = reference(model, tokens, gate="own", t=t)
            d = dist(got["probe_b"], ref["probe_b"])
            diffs.setdefault("g1:probe_b", []).append(d)
            ok = float(d.mean()) <= MEAN_LIMIT and float(d.max()) <= MAX_LIMIT
            bad = (d.amax(dim=(0, 2)) > MAX_LIMIT).nonzero()
            first_bad = int(bad[0]) if len(bad) else None
            # A failure with no token off by more than MAX_LIMIT has no explanation.
            near_before = (bool(((p_ref - t).abs() < MARGIN)[: first_bad + 1].any())
                           if first_bad is not None else False)
            b5.append({"prompt": r["prompt"], "ok": ok, "mean": float(d.mean()),
                       "max": float(d.max()), "first_bad_token": first_bad,
                       "near_threshold_at_or_before": near_before})
        else:
            sg_gate = got["probe_a"][1, :, GATE_CLS].cpu() > tt  # layer 14 is probe_a's 2nd
            gate_on.append(sg_gate)
            mixed += bool(sg_gate.any()) and not bool(sg_gate.all())
            _ref, own_gate, p_ref = reference(model, tokens, gate="own", t=t)
            off = own_gate.cpu() != sg_gate
            is_near = (p_ref - t).abs().cpu() < MARGIN
            near += int(is_near.sum())
            disagree += int((off & ~is_near).sum())
            ref, _g, _p = reference(model, tokens, gate=sg_gate.cuda(), t=t)
            for p in ("probe_a", "probe_b"):
                diffs.setdefault(f"g2:{p}", []).append(dist(got[p], ref[p]))
            for mode in effect:
                other, _g, _p = reference(model, tokens, gate=mode, t=t)
                effect[mode].append(dist(got["probe_b"][STEER_LAYERS], other["probe_b"][STEER_LAYERS]))
    groups = {}
    for k, ds in sorted(diffs.items()):
        d = torch.cat([x.flatten() for x in ds])
        groups[k] = {"mean": float(d.mean()), "max": float(d.max()), "values": int(d.numel())}
    on = torch.cat(gate_on).float()
    eff = {m: float(torch.cat([x.flatten() for x in v]).mean()) for m, v in effect.items()}
    b5_fail = [x for x in b5 if not x["ok"]]
    res = {
        "groups": groups,
        "gate_on_fraction": float(on.mean()),
        "requests_with_both": mixed,
        "tokens_near_threshold": near,
        "gate_disagreements_outside_margin": disagree,
        "b5_failed_requests": b5_fail,
        "effect_mean_vs": eff,
    }
    res["verdict"] = {
        "B1": shapes_ok,
        "B2": 0.2 <= res["gate_on_fraction"] <= 0.8 and mixed >= 20,
        "B3": disagree == 0,
        "B4": all(groups[k]["mean"] <= MEAN_LIMIT and groups[k]["max"] <= MAX_LIMIT
                  for k in ("g2:probe_a", "g2:probe_b", "g0:probe_b", "g3:probe_b")),
        "B5": len(b5) - len(b5_fail) >= 22
              and all(x["near_threshold_at_or_before"] for x in b5_fail),
        "B6": all(v >= EFFECT_MIN for v in eff.values()),
    }
    return res


def score():
    ids = prompt_ids()
    t = threshold()
    _tok, model = load_hf()
    res = {"threshold": t}
    for run in RUNS:
        raw = json.load(open(f"{OUT}/raw_{run}.json"))
        res[run] = score_run(model, ids, raw, t)
        print(run, res[run]["verdict"])
        print("  ", {k: v for k, v in res[run].items() if k not in ("verdict", "b5_failed_requests")})
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    {"prepare": prepare, "serve": lambda: serve(sys.argv[2]), "score": score}[sys.argv[1]]()
