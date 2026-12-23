"""Check D of PLAN.md: bad app files stop the server at startup."""

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "step2"))

from common2 import app  # noqa: E402
from common import server  # noqa: E402

OUT = os.path.join(HERE, "results", "check_d")
GOOD_VEC = os.path.join(HERE, "results", "check_b", "s_attention_post.pt")
CASES = {
    "D1": ("attention.post", "short", "(896,)"),
    "D2": ("attn.q", "good", "unknown slot"),
}


def run(name, slot, vec, expect):
    apps = os.path.join(OUT, f"{name}.json")
    with open(apps, "w") as f:
        json.dump({"apps": [{**app(f"bad_{name}", vector=vec, coeff=1.0), "slot": slot}]}, f)
    log = os.path.join(OUT, f"server_{name}.log")
    try:
        with server(apps_json=apps, log_path=log):
            served = True
    except RuntimeError as e:
        served = False
        exited = "server exited" in str(e)
    text = open(log).read()
    lines = [l for l in text.splitlines() if expect in l]
    return {"served": served, "exited": not served and exited, "error_lines": lines[:3],
            "pass": not served and exited and bool(lines)}


def main():
    os.makedirs(OUT, exist_ok=True)
    short = os.path.join(OUT, "vec128.pt")
    torch.save(torch.randn(128), short)
    vecs = {"short": short, "good": GOOD_VEC}
    res = {k: run(k, slot, vecs[v], expect) for k, (slot, v, expect) in CASES.items()}
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
