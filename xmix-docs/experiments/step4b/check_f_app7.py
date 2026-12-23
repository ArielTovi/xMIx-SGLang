"""Check F1's last clause: app7 (layers 11 to 30) compiles, and the server refuses it."""

import json
import os

from common4b import RESULTS, compile_cli, server

EXAMPLES = os.path.expanduser("~/xMIx/vllm/activations_extractor/applications/xmix_examples")
OUT = os.path.join(RESULTS, "check_f_app7")


def main():
    os.makedirs(OUT, exist_ok=True)
    code, _o, err = compile_cli([os.path.join(EXAMPLES, "app7.xmix")], OUT)
    res = {"compiled": code == 0, "compile_error": err.strip()[-300:] if code else None}
    log = os.path.join(OUT, "server.log")
    try:
        with server(apps_json=os.path.join(OUT, "apps.json"), log_path=log):
            res["server_started"] = True
    except RuntimeError as e:
        res["server_started"] = False
        res["server_error"] = str(e)
    refusals = [line.strip() for line in open(log) if "no layers" in line]
    res["refusal_line"] = refusals[-1][-200:] if refusals else None
    res["F1_app7"] = res["compiled"] and not res["server_started"] and bool(refusals)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
