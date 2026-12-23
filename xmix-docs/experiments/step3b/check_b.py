"""Checks B and C1 of PLAN.md: read values against PyTorch, in mixed batches."""

import json
import os

import torch

from common3b import (
    HERE,
    PROBES,
    PROMPTS,
    RUNS,
    chat_ids,
    generate,
    load_hf,
    make_apps,
    reference_values,
    server,
)

OUT = os.path.join(HERE, "results", "check_b")
GEN = 16
GROUPS = [[], ["probe_a"], ["probe_b"], ["probe_a", "probe_b", "steer_attn"]]
MEAN_LIMIT, MAX_LIMIT, ORDER_MIN, STD_MIN = 0.005, 0.05, 0.02, 0.1


def run_server(name, extra, apps, ids):
    with server(apps_json=apps, log_path=f"{OUT}/server_{name}.log", extra=extra):
        out = generate(input_ids=ids, xmix_apps=[GROUPS[i % 4] for i in range(len(ids))],
                       max_new_tokens=GEN, ignore_eos=True)
    return [(gen, meta) for gen, _lp, meta in out]


def score_run(model, ids, results):
    per = {}  # (group, probe) -> lists
    c1 = True
    for i, (prompt_ids, (gen, meta)) in enumerate(zip(ids, results)):
        apps = GROUPS[i % 4]
        probes = [a for a in apps if a in PROBES]
        keys = sorted(k for k in meta if k.startswith("xmix_read:"))
        c1 &= keys == sorted("xmix_read:" + p for p in probes)
        if not probes:
            continue
        tokens = prompt_ids + gen[:-1]
        steer = "steer_attn" in apps
        ref = reference_values(model, tokens, probes=probes, steer=steer)
        after = reference_values(model, tokens, probes=["probe_a"], steer=True,
                                 read_after_write=True) if steer else None
        for p in probes:
            got = torch.tensor(meta["xmix_read:" + p], device="cuda").float()
            layers, classes = len(PROBES[p][1]), PROBES[p][2]
            d = per.setdefault((i % 4, p), {"shape_ok": True, "diff": [], "ref": [], "after": []})
            d["shape_ok"] &= tuple(got.shape) == (layers, len(prompt_ids) + GEN - 1, classes)
            if tuple(got.shape) != tuple(ref[p].shape):
                continue
            d["diff"].append((got - ref[p]).abs().flatten())
            d["ref"].append(ref[p].flatten())
            if after is not None and p == "probe_a":
                d["after"].append((got - after[p]).abs().flatten())
    groups = {}
    for (g, p), d in sorted(per.items()):
        diff, ref = torch.cat(d["diff"]), torch.cat(d["ref"])
        r = {"B1_shape": d["shape_ok"], "mean": float(diff.mean()), "max": float(diff.max()),
             "ref_std": float(ref.std()), "values": int(diff.numel())}
        r["B2"] = r["mean"] <= MEAN_LIMIT and r["max"] <= MAX_LIMIT
        r["B4"] = r["ref_std"] >= STD_MIN
        if d["after"]:
            r["mean_vs_read_after_write"] = float(torch.cat(d["after"]).mean())
            r["B3"] = r["mean_vs_read_after_write"] >= ORDER_MIN
        groups[f"g{g}:{p}"] = r
    verdict = {
        "B1": all(r["B1_shape"] for r in groups.values()),
        "B2": all(r["B2"] for r in groups.values()),
        "B3": all(r["B3"] for r in groups.values() if "B3" in r),
        "B4": all(r["B4"] for r in groups.values()),
        "C1": c1,
    }
    return {"verdict": verdict, "groups": groups}


def main():
    os.makedirs(OUT, exist_ok=True)
    apps = make_apps()
    tok, model = load_hf()
    ids = [chat_ids(tok, p) for p in PROMPTS]
    del model
    torch.cuda.empty_cache()
    raw = {name: run_server(name, extra, apps, ids) for name, extra in RUNS.items()}
    _tok, model = load_hf()
    res = {name: score_run(model, ids, r) for name, r in raw.items()}
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    for name, r in res.items():
        print(name, r["verdict"])
        for g, v in r["groups"].items():
            print("  ", g, {k: (round(x, 5) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    main()
