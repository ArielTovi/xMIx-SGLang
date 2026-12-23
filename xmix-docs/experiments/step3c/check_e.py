"""Check E of PLAN.md: bad conditions stop the server at startup.

    check_e.py NAME   # one case (XMIX_CHECK_GPU / XMIX_CHECK_PORT pick the GPU)
    check_e.py collect
"""

import glob
import json
import os
import sys

from common3c import HERE, probe_apps, server, steer, threshold, write_apps

OUT = os.path.join(HERE, "results", "check_e")
CASES = {
    # name: (bad write app, strings the error line must hold)
    "E1": (lambda t: steer("bad", threshold=t, layer=13), ["13", "[2, 14, 22]"]),
    "E2": (lambda t: steer("bad", threshold=t, cls=2), ["cls 2", "2 classes"]),
    "E3": (lambda t: steer("bad", threshold=t, layers=list(range(10, 24))),
           ["layer 14", "first layer 10"]),
    "E4": (lambda t: steer("bad", threshold=t, probe="steer_always"),
           ["'steer_always'", "not a linear_probe"]),
}


def run(name):
    make_app, expect = CASES[name]
    apps = write_apps(os.path.join(OUT, f"{name}.json"),
                      [make_app(threshold()), steer("steer_always")] + probe_apps())
    log = os.path.join(OUT, f"server_{name}.log")
    served, exited = False, False
    try:
        with server(apps_json=apps, log_path=log):
            served = True
    except RuntimeError as e:
        exited = "server exited" in str(e)
    lines = [l for l in open(log).read().splitlines() if all(x in l for x in expect)]
    res = {"served": served, "exited": exited, "error_lines": lines[:3],
           "pass": not served and exited and bool(lines)}
    json.dump(res, open(os.path.join(OUT, f"{name}.result.json"), "w"), indent=1)


def collect():
    res = {os.path.basename(p).split(".")[0]: json.load(open(p))
           for p in sorted(glob.glob(os.path.join(OUT, "E*.result.json")))}
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    collect() if sys.argv[1] == "collect" else run(sys.argv[1])
