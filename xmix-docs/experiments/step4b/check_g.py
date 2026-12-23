"""Check G of PLAN.md (report only): the decode cost of the step-4b apps. GPU 2, alone."""

import collections
import json
import os
import secrets
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
# Step 3b's check_d (and step 2's check_e under it) share module names with this directory.
sys.path.remove(HERE)
sys.path.insert(0, os.path.join(EXP, "step3b"))
import check_d as d3b  # noqa: E402  step 3b's trace helpers
from check_e import analyze, profile  # noqa: E402  step 2's workload, via step 3b's path
import check_e  # noqa: E402

sys.path.insert(0, HERE)
from common4b import COMPILED, server  # noqa: E402

OUT = os.path.join(HERE, "results", "check_g")
USED = ["q1", "q3", "q4"]


def main():
    os.makedirs(OUT, exist_ok=True)
    check_e.OUT = d3b.OUT = OUT
    key = secrets.token_hex(16)
    with server(apps_json=os.path.join(COMPILED, "apps.json"), log_path=f"{OUT}/server.log",
                env_extra={"SGLANG_ADMIN_API_KEY": key}):
        profile(key=key, name="apps_unused", apps=None)
        profile(key=key, name="writes_used", apps=USED)
    names = ("apps_unused", "writes_used")
    r = {n: {k: v for k, v in analyze(n).items() if k != "eager_gap_histogram"} for n in names}
    dec = {n: d3b.replays(n) for n in names}
    for n in names:
        r[n]["step_period_us"] = d3b.step_period_us(dec[n])
    base = json.load(open(d3b.BASELINE))["names"]
    step = [check_e.short(e["name"]) for e in dec["apps_unused"][len(dec["apps_unused"]) // 2]]
    only_inserts, groups = d3b.inserted_kernels(step, base)
    res = {
        **r,
        "baseline_kernels": len(base),
        "only_insertions_vs_baseline": only_inserts,
        "inserted_groups": collections.Counter(" | ".join(g) for g in groups).most_common(),
        "inserted_kernels": sum(len(g) for g in groups),
        "ratio_replay_used_vs_unused": r["writes_used"]["step_wall_us"]
        / r["apps_unused"]["step_wall_us"],
        "ratio_period_used_vs_unused": r["writes_used"]["step_period_us"]
        / r["apps_unused"]["step_period_us"],
    }
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
