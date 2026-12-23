"""Check E of PLAN.md: bad probe files stop the server at startup."""

import json
import os

import torch

from common3b import HERE, server

OUT = os.path.join(HERE, "results", "check_e")


def run(name, weights, bias, expect):
    wp, bp = os.path.join(OUT, f"{name}_w.pt"), os.path.join(OUT, f"{name}_b.pt")
    torch.save(weights, wp)
    torch.save(bias, bp)
    apps = os.path.join(OUT, f"{name}.json")
    with open(apps, "w") as f:
        json.dump({"apps": [{"name": f"bad_{name}", "op": "linear_probe", "slot": "mlp.post",
                             "layers": [3], "weights": wp, "bias": bp}]}, f)
    log = os.path.join(OUT, f"server_{name}.log")
    served, exited = False, False
    try:
        with server(apps_json=apps, log_path=log):
            served = True
    except RuntimeError as e:
        exited = "server exited" in str(e)
    lines = [l for l in open(log).read().splitlines() if all(x in l for x in expect)]
    return {"served": served, "exited": exited, "error_lines": lines[:3],
            "pass": not served and exited and bool(lines)}


def main():
    os.makedirs(OUT, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    res = {
        "E1": run("E1", torch.randn(2, 128, generator=g).half(), torch.zeros(2).half(), ["896"]),
        "E2": run("E2", torch.randn(2, 896, generator=g).half(), torch.zeros(3).half(), ["3", "2 classes"]),
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
