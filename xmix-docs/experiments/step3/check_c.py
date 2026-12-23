"""Check C of PLAN.md: the four slots' kernels in the decode graph, and their idle cost."""

import collections
import glob
import gzip
import json
import os
import secrets
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Step 2's check_e imports step 1's check_c by name, so this directory leaves the path.
sys.path.remove(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "step2"))

import check_e  # noqa: E402  step 2's profiler workload and trace analysis
from common import server  # noqa: E402

OUT = os.path.join(HERE, "results", "check_c")
APPS = os.path.join(HERE, "results", "check_b", "apps.json")
BASELINE = os.path.expanduser("~/xmix-profiling/baseline-2026-12-20/decode_step_A.json")
ADD = "_add_vector_masked_kernel"
SKIP = "memcpy32_post"
NORM_END = "vectorized_elementwise_kernel:float16_copy_kernel_cuda"
RESID_ADD = "vectorized_elementwise_kernel:CUDAFunctor_add<c10::Half>"
GEMV, SPLITK = "gemv2T_kernel_val", "splitKreduce_kernel"
# (kernel before, kernel after) each slot's add, memcpy32_post skipped.
EXPECT = {
    "norm.pre_attn": (NORM_END, GEMV),
    "attention.post": (SPLITK, RESID_ADD),
    "norm.pre_mlp": (NORM_END, GEMV),
    "mlp.post": (SPLITK, RESID_ADD),
}
SLOTS = list(EXPECT)


def middle_step(name):
    ev = json.load(gzip.open(glob.glob(f"{OUT}/{name}/*.gz")[0]))["traceEvents"]
    by = collections.defaultdict(list)
    for e in ev:
        if e.get("cat") == "kernel" and e["args"].get("graph node id"):
            by[e["args"]["correlation"]].append(e)
    dec = sorted([sorted(v, key=lambda e: e["ts"]) for v in by.values() if len(v) > 500],
                 key=lambda v: v[0]["ts"])
    return [check_e.short(e["name"]) for e in dec[len(dec) // 2]]


def neighbours(step, i):
    j = i - 1
    while step[j] in (SKIP, ADD):
        j -= 1
    k = i + 1
    while step[k] in (SKIP, ADD):
        k += 1
    return step[j], step[k]


def placement(step):
    adds = [i for i, n in enumerate(step) if n == ADD]
    bad = []
    for n, i in enumerate(adds):
        layer, slot = divmod(n, 4)
        before, after = neighbours(step, i)
        want_before, want_after = EXPECT[SLOTS[slot]]
        if layer == 23 and SLOTS[slot] == "mlp.post":
            want_after = None  # the final norm's first kernel
        if before != want_before or (want_after is not None and after != want_after):
            bad.append({"layer": layer, "slot": SLOTS[slot], "before": before, "after": after})
    return len(adds), bad


def main():
    os.makedirs(OUT, exist_ok=True)
    check_e.OUT = OUT
    key = secrets.token_hex(16)
    env = {"SGLANG_ADMIN_API_KEY": key}
    with server(apps_json=None, log_path=f"{OUT}/server_none.log", env_extra=env):
        check_e.profile(key=key, name="no_apps_server", apps=None)
    with server(apps_json=APPS, log_path=f"{OUT}/server_apps.log", env_extra=env):
        check_e.profile(key=key, name="apps_unused", apps=None)
    r = {n: check_e.analyze(n) for n in ("no_apps_server", "apps_unused")}
    base = json.load(open(BASELINE))["names"]
    step = middle_step("apps_unused")
    n_adds, misplaced = placement(step)
    res = {
        **{n: {k: v for k, v in d.items() if k != "eager_gap_histogram"} for n, d in r.items()},
        "adds_in_step": n_adds,
        "misplaced": misplaced,
        "C1": r["apps_unused"]["kernels_per_replay"] == [900] and n_adds == 96,
        "C2": [n for n in step if n != ADD] == base,
        "C3": n_adds == 96 and not misplaced,
        "C4": r["apps_unused"]["step_wall_us"] <= 1.05 * r["no_apps_server"]["step_wall_us"],
        "step_time_ratio": r["apps_unused"]["step_wall_us"] / r["no_apps_server"]["step_wall_us"],
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
