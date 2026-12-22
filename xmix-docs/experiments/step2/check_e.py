"""Check E of PLAN.md: decode-graph kernels and step time with apps installed."""

import collections
import glob
import gzip
import json
import os
import secrets
import statistics

from common2 import HERE, post_json
from common import post, server
from check_c import PROMPT, short  # step 1's workload and kernel naming

OUT = os.path.join(HERE, "results", "check_e")
APPS = os.path.join(HERE, "results", "check_b", "apps.json")
SP = {"temperature": 0, "max_new_tokens": 64, "ignore_eos": True}


def profile(*, key, name, apps):
    body = {"text": PROMPT, "sampling_params": SP}
    if apps is not None:
        body["xmix_apps"] = apps
    post_json("/generate", body, key=key)
    post("/flush_cache", {}, key=key)
    post("/start_profile", {"output_dir": f"{OUT}/{name}", "activities": ["CPU", "GPU"],
                            "detailed_annotations": True}, key=key)
    post_json("/generate", body, key=key)
    post("/stop_profile", {}, key=key)
    post("/flush_cache", {}, key=key)


def analyze(name):
    ev = json.load(gzip.open(glob.glob(f"{OUT}/{name}/*.gz")[0]))["traceEvents"]
    k = sorted([e for e in ev if e.get("cat") == "kernel"], key=lambda e: e["ts"])
    by = collections.defaultdict(list)
    for e in k:
        if e["args"].get("graph node id"):
            by[e["args"]["correlation"]].append(e)
    dec = sorted([sorted(v, key=lambda e: e["ts"]) for v in by.values() if len(v) > 500],
                 key=lambda v: v[0]["ts"])
    gaps = []
    for a, b in zip(dec, dec[1:]):
        t0, t1 = a[-1]["ts"], b[0]["ts"]
        gaps.append(collections.Counter(
            short(e["name"]) for e in k if t0 < e["ts"] < t1 and not e["args"].get("graph node id")))
    adds = [e["dur"] for v in dec for e in v if e["name"] == "_add_vector_masked_kernel"]
    return {
        "replays": len(dec),
        "kernels_per_replay": sorted({len(v) for v in dec}),
        "step_wall_us": statistics.median(v[-1]["ts"] + v[-1]["dur"] - v[0]["ts"] for v in dec),
        "add_kernel_us_median": statistics.median(adds) if adds else None,
        "eager_per_gap_median": statistics.median(sum(g.values()) for g in gaps),
        "eager_gap_histogram": dict(sum(gaps, collections.Counter()).most_common()),
        "graph_memcpy": sum(1 for e in ev if e.get("cat") == "gpu_memcpy" and e["args"].get("graph node id")),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    key = secrets.token_hex(16)
    env = {"SGLANG_ADMIN_API_KEY": key}
    with server(apps_json=None, log_path=f"{OUT}/server_none.log", env_extra=env):
        profile(key=key, name="no_apps_server", apps=None)
    with server(apps_json=APPS, log_path=f"{OUT}/server_apps.log", env_extra=env):
        profile(key=key, name="apps_unused", apps=None)
        profile(key=key, name="apps_used", apps=["rand_all"])
    r = {n: analyze(n) for n in ("no_apps_server", "apps_unused", "apps_used")}
    base = r["no_apps_server"]
    gap_diff = {
        n: dict(collections.Counter(r[n]["eager_gap_histogram"]) - collections.Counter(base["eager_gap_histogram"]))
        for n in ("apps_unused", "apps_used")
    }
    res = {
        **r,
        "extra_eager_kernels_vs_no_apps": gap_diff,
        "E1": r["apps_unused"]["kernels_per_replay"] == [852] and r["apps_used"]["kernels_per_replay"] == [852],
        "E2": r["apps_unused"]["step_wall_us"] <= 1.03 * base["step_wall_us"],
        "E3": r["apps_used"]["step_wall_us"]
        <= 1.03 * (5448.08 + r["apps_unused"]["step_wall_us"] - base["step_wall_us"]),
        "E4_graph": r["apps_used"]["graph_memcpy"] == 0,
        "E4_unused_eager_same": r["apps_unused"]["eager_per_gap_median"] == base["eager_per_gap_median"],
        "E4_used_at_most_2_more": r["apps_used"]["eager_per_gap_median"] - base["eager_per_gap_median"] <= 2,
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if "histogram" not in str(k)}, indent=1, default=str))


if __name__ == "__main__":
    main()
