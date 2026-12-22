"""Check B of PLAN.md: SGLang with the all-layer add_vector app vs a PyTorch reference."""

import json
import os
import statistics

import torch

from common import (
    CHECK_PROMPTS,
    HERE,
    chat_ids,
    load_hf,
    server,
    sglang_generate,
    steered,
    teacher_forced,
)

OUT = os.path.join(HERE, "results", "check_b")
GEN = 48
LAYERS = list(range(24))


@torch.no_grad()
def median_residual_norm(model, prompts):
    norms = []

    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        norms.extend(h[0].float().norm(dim=-1).tolist())

    handles = [l.register_forward_hook(hook) for l in model.model.layers]
    for p in prompts:
        model(torch.tensor([p], device="cuda"))
    for h in handles:
        h.remove()
    return statistics.median(norms)


def diff(a, b):
    d = [abs(x - y) for xs, ys in zip(a, b) for x, y in zip(xs, ys)]
    return {"mean": sum(d) / len(d), "max": max(d), "n": len(d)}


def score(model, prompts, runs):
    lps, matches, first = [], 0, []
    for p, (gen, _) in zip(prompts, runs):
        lp, miss = teacher_forced(model, prompt_ids=p, gen_ids=gen)
        lps.append(lp)
        first.append(miss)
        matches += miss == len(gen)
    return lps, matches, first


def main():
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_hf()
    prompts = [chat_ids(tok, s) for s in CHECK_PROMPTS]
    m = median_residual_norm(model, prompts)
    v = torch.randn(896, generator=torch.Generator().manual_seed(0))
    v = v / v.norm()
    coeff = 0.05 * m
    torch.save(v, f"{OUT}/vector.pt")
    apps = f"{OUT}/apps.json"
    with open(apps, "w") as f:
        json.dump({"apps": [{"name": "rand_all", "op": "add_vector", "slot": "mlp.post",
                             "layers": "all", "vector": f"{OUT}/vector.pt", "coeff": coeff}]}, f)
    del model
    torch.cuda.empty_cache()

    runs = {}
    for name, cfg in (("plain", None), ("steered", apps)):
        with server(apps_json=cfg, log_path=f"{OUT}/server_{name}.log"):
            runs[name] = sglang_generate(input_ids=prompts, max_new_tokens=GEN, ignore_eos=True)
    assert all(len(g) == GEN for r in runs.values() for g, _ in r)

    tok, model = load_hf()
    ref_plain, match_plain, first_plain = score(model, prompts, runs["plain"])
    ref_plain_on_steered, _, _ = score(model, prompts, runs["steered"])
    with steered(model, layers=LAYERS, vector=v, coeff=coeff):
        ref_steered, match_steered, first_steered = score(model, prompts, runs["steered"])

    sg = {k: [lp for _, lp in r] for k, r in runs.items()}
    N = diff(sg["plain"], ref_plain)
    S = diff(sg["steered"], ref_steered)
    E = diff(sg["steered"], ref_plain_on_steered)
    res = {
        "median_residual_norm": m, "coeff": coeff, "N": N, "S": S, "E": E,
        "greedy_match_plain": match_plain, "greedy_match_steered": match_steered,
        "first_divergence_plain": first_plain, "first_divergence_steered": first_steered,
        "B1": S["mean"] <= 2 * N["mean"] + 0.01 and S["max"] <= 2 * N["max"] + 0.05,
        "B2": E["mean"] >= 10 * N["mean"],
        "B3": match_steered >= match_plain - 2,
        "texts": {k: [tok.decode(g) for g, _ in r] for k, r in runs.items()},
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "texts"}, indent=1))


if __name__ == "__main__":
    main()
