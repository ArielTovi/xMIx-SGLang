"""Check B of PLAN.md: each of xMIx's four slots against PyTorch, in mixed batches."""

import contextlib
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "step2"))

from common2 import app, generate, write_apps  # noqa: E402
from common import CHECK_PROMPTS, chat_ids, load_hf, server, teacher_forced  # noqa: E402

OUT = os.path.join(HERE, "results", "check_b")
GEN = 48
N_MEAN, N_MAX = 0.0027084858920360944, 0.020928621292114258  # step 1 noise floor
EXTRA_PROMPTS = [
    "Explain how a rainbow forms.",
    "Write a haiku about the sea.",
    "What are three ways to save energy at home?",
    "Describe how a compass works.",
    "Give advice for a first job interview.",
    "Why do leaves change color in the fall?",
    "Suggest a weekend hobby for someone who likes music.",
    "How does a library organize its books?",
]
SLOTS = ["norm.pre_attn", "attention.post", "norm.pre_mlp", "mlp.post"]
APP = {s: "s_" + s.replace(".", "_") for s in SLOTS}
GROUPS = [[]] + [[APP[s]] for s in SLOTS] + [[APP[s] for s in SLOTS]]
RUNS = {"default": [], "chunked_mixed": ["--chunked-prefill-size", "16", "--enable-mixed-chunk"]}


def slot_module(layer, slot):
    return {
        "norm.pre_attn": layer.input_layernorm,
        "attention.post": layer.self_attn.o_proj,
        "norm.pre_mlp": layer.post_attention_layernorm,
        "mlp.post": layer.mlp,
    }[slot]


@contextlib.contextmanager
def hooks(model, fns):
    handles = []
    for layer in model.model.layers:
        for slot, fn in fns.items():
            handles.append(slot_module(layer, slot).register_forward_hook(fn))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def median_norms(model, prompts):
    norms = {s: [] for s in SLOTS}

    def record(slot):
        def fn(_m, _i, out):
            norms[slot].extend(out[0].float().norm(dim=-1).tolist())
        return fn

    with hooks(model, {s: record(s) for s in SLOTS}):
        for p in prompts:
            model(torch.tensor([p], device="cuda"))
    return {s: statistics.median(v) for s, v in norms.items()}


def adder(vec, coeff):
    v = vec.to("cuda", torch.float32)

    def fn(_m, _i, out):
        return (out.float() + coeff * v).to(out.dtype)
    return fn


def main():
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_hf()
    prompts = [chat_ids(tok, s) for s in CHECK_PROMPTS + EXTRA_PROMPTS]
    med = median_norms(model, prompts)
    vecs, coeffs, specs = {}, {}, []
    for k, s in enumerate(SLOTS):
        v = torch.randn(896, generator=torch.Generator().manual_seed(10 + k))
        vecs[s], coeffs[s] = v / v.norm(), 0.05 * med[s]
        path = f"{OUT}/{APP[s]}.pt"
        torch.save(vecs[s], path)
        specs.append({**app(APP[s], vector=path, coeff=coeffs[s]), "slot": s})
    apps = write_apps(f"{OUT}/apps.json", specs)
    del model
    torch.cuda.empty_cache()

    group_of = [i % len(GROUPS) for i in range(len(prompts))]
    outs = {}
    for run, extra in RUNS.items():
        with server(apps_json=apps, log_path=f"{OUT}/server_{run}.log", extra=extra):
            outs[run] = generate(input_ids=prompts, xmix_apps=[GROUPS[g] for g in group_of],
                                 max_new_tokens=GEN, ignore_eos=True)

    tok, model = load_hf()
    res = {"median_norms": med, "coeffs": coeffs, "runs": {}}
    for run, out in outs.items():
        groups = {}
        for g, names in enumerate(GROUPS):
            slots = [s for s in SLOTS if APP[s] in names]
            idx = [i for i in range(len(prompts)) if group_of[i] == g]
            d, e, matches = [], [], 0
            for i in idx:
                gen, lp, _ = out[i]
                with hooks(model, {s: adder(vecs[s], coeffs[s]) for s in slots}):
                    ref, miss = teacher_forced(model, prompt_ids=prompts[i], gen_ids=gen)
                plain, _ = teacher_forced(model, prompt_ids=prompts[i], gen_ids=gen)
                d += [abs(a - b) for a, b in zip(lp, ref)]
                e += [abs(a - b) for a, b in zip(lp, plain)]
                matches += miss == len(gen)
            mean, mx, eff = sum(d) / len(d), max(d), sum(e) / len(e)
            groups[f"g{g}"] = {
                "slots": slots, "mean": mean, "max": mx, "effect_vs_plain": eff,
                "greedy_match": matches,
                "B1": mean <= 2 * N_MEAN + 0.01 and mx <= 2 * N_MAX + 0.05,
                "B3": matches >= 2,
                "B4": eff >= 10 * N_MEAN if slots else None,
            }
        gs = groups.values()
        res["runs"][run] = {
            "groups": groups,
            "B1": all(v["B1"] for v in gs),
            "B2": groups["g0"]["B1"],
            "B3": all(v["B3"] for v in gs),
            "B4": all(v["B4"] for v in gs if v["B4"] is not None),
            "texts": [tok.decode(g) for g, _, _ in out],
        }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print("median norms", med)
    for run, r in res["runs"].items():
        print(run, {k: r[k] for k in ("B1", "B2", "B3", "B4")})
        for g, v in r["groups"].items():
            print("  ", g, v)


if __name__ == "__main__":
    main()
