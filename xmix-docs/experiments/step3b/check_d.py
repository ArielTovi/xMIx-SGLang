"""Check D of PLAN.md: decode-graph kernels and the cost of read apps."""

import collections
import difflib
import glob
import gzip
import json
import os
import secrets
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Step 2's check_e imports step 1's check_c by name, so this directory leaves the path.
sys.path.remove(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "step2"))

import check_e  # noqa: E402  step 2's profiler workload and trace analysis
from common import server  # noqa: E402

sys.path.insert(0, HERE)
from common3b import make_apps  # noqa: E402

OUT = os.path.join(HERE, "results", "check_d")
BASELINE = os.path.expanduser("~/xmix-profiling/baseline-2026-12-20/decode_step_A.json")
PROBE_LAYERS = 3 + 24
ADD = "_add_vector_masked_kernel"


def replays(name):
    ev = json.load(gzip.open(glob.glob(f"{OUT}/{name}/*.gz")[0]))["traceEvents"]
    by = collections.defaultdict(list)
    for e in ev:
        if e.get("cat") == "kernel" and e["args"].get("graph node id"):
            by[e["args"]["correlation"]].append(e)
    return sorted([sorted(v, key=lambda e: e["ts"]) for v in by.values() if len(v) > 500],
                  key=lambda v: v[0]["ts"])


def step_period_us(dec):
    """Median time from one decode replay's start to the next: replay plus everything between."""
    return statistics.median(b[0]["ts"] - a[0]["ts"] for a, b in zip(dec, dec[1:]))


def inserted_kernels(step, base):
    ops = difflib.SequenceMatcher(None, base, step, autojunk=False).get_opcodes()
    only_inserts = all(tag in ("equal", "insert") for tag, *_ in ops)
    groups = [tuple(step[j1:j2]) for tag, _i1, _i2, j1, j2 in ops if tag == "insert"]
    return only_inserts, groups


def main():
    os.makedirs(OUT, exist_ok=True)
    check_e.OUT = OUT
    apps = make_apps()
    key = secrets.token_hex(16)
    env = {"SGLANG_ADMIN_API_KEY": key}
    with server(apps_json=None, log_path=f"{OUT}/server_none.log", env_extra=env):
        check_e.profile(key=key, name="no_apps_server", apps=None)
    with server(apps_json=apps, log_path=f"{OUT}/server_apps.log", env_extra=env):
        check_e.profile(key=key, name="apps_unused", apps=None)
        check_e.profile(key=key, name="probe_b_used", apps=["probe_b"])
    names = ("no_apps_server", "apps_unused", "probe_b_used")
    r = {n: {k: v for k, v in check_e.analyze(n).items() if k != "eager_gap_histogram"} for n in names}
    dec = {n: replays(n) for n in names}
    for n in names:
        r[n]["step_period_us"] = step_period_us(dec[n])
    base = json.load(open(BASELINE))["names"]
    step = [check_e.short(e["name"]) for e in dec["apps_unused"][len(dec["apps_unused"]) // 2]]
    only_inserts, groups = inserted_kernels(step, base)
    inserted = [k for g in groups for k in g]
    adds = inserted.count(ADD)
    probe_kernels = len(inserted) - adds
    res = {
        **r,
        "inserted_groups": collections.Counter(" | ".join(g) for g in groups).most_common(),
        "adds_inserted": adds,
        "probe_kernels_inserted": probe_kernels,
        "probe_kernels_per_layer": probe_kernels / PROBE_LAYERS,
        "D1": (len(r["apps_unused"]["kernels_per_replay"]) == 1 and only_inserts
               and adds == 24 and probe_kernels % PROBE_LAYERS == 0),
        "D2_ratio_replay": r["apps_unused"]["step_wall_us"] / r["no_apps_server"]["step_wall_us"],
        "D3_ratio_period": r["probe_b_used"]["step_period_us"] / r["apps_unused"]["step_period_us"],
        "D3_ratio_replay": r["probe_b_used"]["step_wall_us"] / r["apps_unused"]["step_wall_us"],
    }
    res["D2"] = res["D2_ratio_replay"] <= 1.10
    res["D3"] = res["D3_ratio_period"] <= 1.05
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
