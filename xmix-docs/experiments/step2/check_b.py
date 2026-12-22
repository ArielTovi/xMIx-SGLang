"""Check B of PLAN.md: four app groups in one batch, against PyTorch references."""

import contextlib
import json
import os

import torch

from common2 import HERE, STEP1, app, generate, write_apps
from common import CHECK_PROMPTS, chat_ids, load_hf, server, steered, teacher_forced

OUT = os.path.join(HERE, "results", "check_b")
GEN = 48
LAYERS = list(range(24))
GROUPS = [[], ["rand_all"], ["rand_all_b"], ["rand_all", "rand_all_b"]]
N_MEAN, N_MAX = 0.0027084858920360944, 0.020928621292114258  # step 1 noise floor
RUNS = {"default": [], "chunked_mixed": ["--chunked-prefill-size", "16", "--enable-mixed-chunk"]}


def setup():
    os.makedirs(OUT, exist_ok=True)
    step1 = json.load(open(os.path.join(STEP1, "results", "check_b", "results.json")))
    coeff = step1["coeff"]
    v0 = torch.load(os.path.join(STEP1, "results", "check_b", "vector.pt"))
    v1 = torch.randn(896, generator=torch.Generator().manual_seed(2))
    v1 = v1 / v1.norm()
    torch.save(v0, f"{OUT}/rand_all.pt")
    torch.save(v1, f"{OUT}/rand_all_b.pt")
    apps = write_apps(f"{OUT}/apps.json", [
        app("rand_all", vector=f"{OUT}/rand_all.pt", coeff=coeff),
        app("rand_all_b", vector=f"{OUT}/rand_all_b.pt", coeff=coeff),
    ])
    return apps, {"rand_all": v0, "rand_all_b": v1}, coeff


def main():
    apps, vectors, coeff = setup()
    tok, model = load_hf()
    prompts = [chat_ids(tok, s) for s in CHECK_PROMPTS]
    del model
    torch.cuda.empty_cache()

    group_of = [i % 4 for i in range(len(prompts))]
    outs = {}
    for run, extra in RUNS.items():
        with server(apps_json=apps, log_path=f"{OUT}/server_{run}.log", extra=extra):
            outs[run] = generate(input_ids=prompts, xmix_apps=[GROUPS[g] for g in group_of],
                                 max_new_tokens=GEN, ignore_eos=True)

    tok, model = load_hf()
    res = {"coeff": coeff, "runs": {}}
    for run, out in outs.items():
        groups = {}
        for g, names in enumerate(GROUPS):
            idx = [i for i in range(len(prompts)) if group_of[i] == g]
            diffs, matches = [], 0
            with contextlib.ExitStack() as stack:
                for n in names:  # Registration order is run order, as in the slot.
                    stack.enter_context(steered(model, layers=LAYERS, vector=vectors[n], coeff=coeff))
                for i in idx:
                    gen, lp, _ = out[i]
                    ref, miss = teacher_forced(model, prompt_ids=prompts[i], gen_ids=gen)
                    diffs += [abs(a - b) for a, b in zip(lp, ref)]
                    matches += miss == len(gen)
            mean, mx = sum(diffs) / len(diffs), max(diffs)
            groups[f"g{g}"] = {
                "apps": names, "mean": mean, "max": mx, "greedy_match": matches,
                "B1": mean <= 2 * N_MEAN + 0.01 and mx <= 2 * N_MAX + 0.05,
                "B3": matches >= 2,
            }
        res["runs"][run] = {
            "groups": groups,
            "B1": all(v["B1"] for v in groups.values()),
            "B2": groups["g0"]["B1"],
            "B3": all(v["B3"] for v in groups.values()),
            "texts": [tok.decode(g) for g, _, _ in out],
        }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    for run, r in res["runs"].items():
        print(run, {k: r[k] for k in ("B1", "B2", "B3")})
        for g, v in r["groups"].items():
            print("  ", g, v)


if __name__ == "__main__":
    main()
