"""Check D of PLAN.md: decode-graph kernels and the cost of a gated write. GPU 2, alone."""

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
from common3c import APPS_DIR, probe_apps, server, steer, threshold, write_apps  # noqa: E402

OUT = os.path.join(HERE, "results", "check_d")
PROBE_LAYERS = 3 + 24
STEER_ADDS = 9
EXPECTED_KERNELS = 804 + 4 * PROBE_LAYERS + STEER_ADDS


def main():
    os.makedirs(OUT, exist_ok=True)
    check_e.OUT = d3b.OUT = OUT
    apps = write_apps(os.path.join(APPS_DIR, "apps_d.json"),
                      [steer("steer_if", threshold=threshold())] + probe_apps())
    key = secrets.token_hex(16)
    with server(apps_json=apps, log_path=f"{OUT}/server_apps.log",
                env_extra={"SGLANG_ADMIN_API_KEY": key}):
        profile(key=key, name="apps_unused", apps=None)
        profile(key=key, name="steer_if_used", apps=["steer_if"])
    names = ("apps_unused", "steer_if_used")
    r = {n: {k: v for k, v in analyze(n).items() if k != "eager_gap_histogram"} for n in names}
    dec = {n: d3b.replays(n) for n in names}
    for n in names:
        r[n]["step_period_us"] = d3b.step_period_us(dec[n])
    base = json.load(open(d3b.BASELINE))["names"]
    step = [check_e.short(e["name"]) for e in dec["apps_unused"][len(dec["apps_unused"]) // 2]]
    only_inserts, groups = d3b.inserted_kernels(step, base)
    inserted = [k for g in groups for k in g]
    adds = inserted.count(d3b.ADD)
    res = {
        **r,
        "expected_kernels": EXPECTED_KERNELS,
        "inserted_groups": collections.Counter(" | ".join(g) for g in groups).most_common(),
        "adds_inserted": adds,
        "probe_kernels_inserted": len(inserted) - adds,
        "D1": (all(r[n]["kernels_per_replay"] == [EXPECTED_KERNELS] for n in names)
               and only_inserts and adds == STEER_ADDS
               and len(inserted) - adds == 4 * PROBE_LAYERS),
        "D2_ratio_replay": r["steer_if_used"]["step_wall_us"] / r["apps_unused"]["step_wall_us"],
        "D2_ratio_period": r["steer_if_used"]["step_period_us"] / r["apps_unused"]["step_period_us"],
    }
    res["D2"] = res["D2_ratio_replay"] <= 1.05
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
