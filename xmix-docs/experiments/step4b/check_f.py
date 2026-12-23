"""Check F1 of PLAN.md: xMIx's own example programs compile to the expected apps.

F2 is step 4's check_f.py, run again.
"""

import json
import os
import tempfile

import torch

from common4b import RESULTS, compile_cli

EXAMPLES = os.path.expanduser("~/xMIx/vllm/activations_extractor/applications/xmix_examples")
OUT = os.path.join(RESULTS, "check_f.json")
# (name, op, layers, condition) per app, from PLAN.md's lowering table.
EXPECTED = {
    "app1": [("app1", "project_out", "all", None)],
    "app2": [("app2", "add_vector", list(range(15, 24)), "token_cond")],
    "app3": [("app3.cond", "cos_sim", [12], None),
             ("app3", "project_out", list(range(15, 24)), "cond:app3.cond")],
    "app4": [("app4", "linear_probe", [13], None)],
    "app6": [("app6", "linear", [13], None)],
    "app7": [("app7", "add_vector", list(range(11, 31)), None)],
    "steer": [("steer.cond", "linear_probe", [18], None),
              ("steer", "add_vector", [23, 24, 25], "cond:steer.cond")],
}


def condition(app):
    if "cond" in app:
        return "cond:" + app["cond"]["probe"]
    return "token_cond" if "token_cond" in app else None


def main():
    d = tempfile.mkdtemp()
    defs = {"self.combined_tensor": torch.randn(3, 896).half(),
            "self.vec_indices": torch.ones(2048, dtype=torch.int32),
            "arg1": torch.randn(3, 896).half(), "cond_arg1": torch.randn(896).half(),
            "_cond_bias": torch.zeros(())}
    extra = ["--define", "cond_arg2=0.5"]
    for name, t in defs.items():
        path = os.path.join(d, name + ".pt")
        torch.save(t, path)
        extra += ["--define", f"{name}={path}"]
    res = {}
    for name, want in EXPECTED.items():
        out = os.path.join(d, name)
        code, _o, err = compile_cli([os.path.join(EXAMPLES, f"{name}.xmix")], out, extra=extra)
        if code != 0:
            res[name] = {"ok": False, "error": err.strip().splitlines()[-1]}
            continue
        apps = json.load(open(os.path.join(out, "apps.json")))["apps"]
        got = [(a["name"], a["op"], a["layers"], condition(a)) for a in apps]
        res[name] = {"ok": got == [tuple(w) for w in want], "apps": got}
    res["verdict"] = {"F1": all(v["ok"] for v in res.values())}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
