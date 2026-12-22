"""Check C of PLAN.md: kernels in the decode graph, with and without the all-layer app."""

import collections
import glob
import gzip
import json
import os
import re
import secrets
import statistics

from common import HERE, post, server

OUT = os.path.join(HERE, "results", "check_c")
BASELINE = os.path.expanduser("~/xmix-profiling/baseline-2026-12-20/decode_step_A.json")
APPS = os.path.join(HERE, "results", "check_b", "apps.json")
PROMPT = (
    "Explain in simple words how a bicycle works, step by step, "
    "and give one everyday example that a child could follow."
)
ADD = "_add_vector_masked_kernel"


def short(n):
    # Same naming as ~/xmix-profiling/baseline-2026-12-20/analyze.py, so names compare.
    n = re.sub(r"\(anonymous namespace\)::|<unnamed>::", "", n)
    m = re.search(
        r"(direct_copy_kernel_cuda|float16_copy_kernel_cuda|pow_tensor_scalar\w*|rsqrt_kernel_cuda|MeanOps"
        r"|CUDAFunctorOnSelf_add<\w+>|CUDAFunctor_add<[\w:]+>|MulFunctor<\w+>|FillFunctor<\w+>)",
        n,
    )
    b = re.match(r"(?:void )?(?:[\w]+::)*(\w+)", n).group(1)
    return b + (":" + m.group(1) if m and "at::native" in n else "")


def profile(name, apps_json):
    key = secrets.token_hex(16)
    sp = {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True}
    with server(apps_json=apps_json, log_path=f"{OUT}/server_{name}.log",
                env_extra={"SGLANG_ADMIN_API_KEY": key}):
        post("/generate", {"text": PROMPT, "sampling_params": sp}, key=key)
        post("/flush_cache", {}, key=key)
        post("/start_profile", {"output_dir": f"{OUT}/{name}", "activities": ["CPU", "GPU"],
                                "detailed_annotations": True}, key=key)
        post("/generate", {"text": PROMPT, "sampling_params": sp}, key=key)
        post("/stop_profile", {}, key=key)


def analyze(name):
    ev = json.load(gzip.open(glob.glob(f"{OUT}/{name}/*.gz")[0]))["traceEvents"]
    k = sorted([e for e in ev if e.get("cat") == "kernel"], key=lambda e: e["ts"])
    by = collections.defaultdict(list)
    for e in k:
        if e["args"].get("graph node id"):
            by[e["args"]["correlation"]].append(e)
    dec = sorted([v for v in by.values() if len(v) > 500], key=lambda v: v[0]["ts"])
    # Eager kernels between consecutive decode replays.
    eager = []
    for a, b in zip(dec, dec[1:]):
        t0, t1 = a[-1]["ts"], b[0]["ts"]
        eager.append(sum(1 for e in k if t0 < e["ts"] < t1 and not e["args"].get("graph node id")))
    graph_copies = [e for e in ev if e.get("cat") == "gpu_memcpy" and e["args"].get("graph node id")]
    return {
        "replays": len(dec),
        "kernels_per_replay": sorted({len(v) for v in dec}),
        "eager_between_replays_median": statistics.median(eager),
        "graph_memcpy": len(graph_copies),
        "step": [short(e["name"]) for e in dec[len(dec) // 2]],
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, apps in (("app", APPS), ("none", None)):
        profile(name, apps)
    base = json.load(open(BASELINE))["names"]
    app, none = analyze("app"), analyze("none")
    step = app["step"]
    adds = [i for i, n in enumerate(step) if n == ADD]
    # Each add sits right after down_proj (gemv + splitK after act_and_mul), before the residual add.
    placed = all(step[i - 3] == "act_and_mul_kernel" and step[i - 1] == "splitKreduce_kernel" for i in adds)
    res = {
        "app": {k: v for k, v in app.items() if k != "step"},
        "none": {k: v for k, v in none.items() if k != "step"},
        "adds_in_step": len(adds),
        "adds_placed_after_down_proj": placed,
        "step_without_adds_equals_baseline": [n for n in step if n != ADD] == base,
        "none_step_equals_baseline": none["step"] == base,
    }
    res["C1"] = (app["kernels_per_replay"] == [828] and len(adds) == 24 and placed
                 and res["step_without_adds_equals_baseline"])
    res["C2"] = app["graph_memcpy"] == 0
    res["C3"] = app["eager_between_replays_median"] == none["eager_between_replays_median"] == 16
    res["C4"] = none["kernels_per_replay"] == [804] and res["none_step_equals_baseline"]
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
