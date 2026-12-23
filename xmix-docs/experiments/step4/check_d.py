"""Check D's server case (PLAN.md): an apps file compiled for bfloat16 stops an fp16 server."""

import json
import os

from common4 import PROGRAMS, RESULTS, compile_cli, server

OUT = os.path.join(RESULTS, "check_d")


def main():
    os.makedirs(OUT, exist_ok=True)
    code, _out, err = compile_cli([os.path.join(PROGRAMS, "p3.xmix")], os.path.join(OUT, "bf16"),
                                  dtype="bfloat16")
    log = os.path.join(OUT, "server_bf16.log")
    served, exited = False, False
    try:
        with server(apps_json=os.path.join(OUT, "bf16", "apps.json"), log_path=log):
            served = True
    except RuntimeError as e:
        exited = "server exited" in str(e)
    lines = [l for l in open(log).read().splitlines() if "compiled for bfloat16" in l and "float16" in l]
    res = {"compile_exit": code, "compile_stderr": err[-300:], "served": served, "exited": exited,
           "error_lines": lines[:2]}
    res["D_dtype"] = code == 0 and not served and exited and bool(lines)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
