"""Step-2 helpers on top of ../step1/common.py."""

import json
import os
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STEP1 = os.path.join(os.path.dirname(HERE), "step1")
sys.path.insert(0, STEP1)

from common import PORT  # noqa: E402


def generate(*, input_ids, xmix_apps, max_new_tokens, ignore_eos, key=None):
    """Greedy batch /generate with per-request apps ([] = none).

    Returns per request (token ids, logprobs, meta_info).
    """
    body = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
            "ignore_eos": ignore_eos,
        },
        "return_logprob": True,
    }
    if xmix_apps is not None:
        body["xmix_apps"] = xmix_apps
    out = post_json("/generate", body, key=key)
    if isinstance(out, dict):
        out = [out]
    res = []
    for o in out:
        lp = o["meta_info"]["output_token_logprobs"]
        res.append(([t for _, t, _ in lp], [l for l, _, _ in lp], o["meta_info"]))
    return res


def post_json(path, body, *, key=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers=headers
    )
    return json.loads(urllib.request.urlopen(req, timeout=1800).read())


def post_status(path, body, *, key=None):
    """(HTTP status, body text) without raising on 4xx."""
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers=headers
    )
    try:
        r = urllib.request.urlopen(req, timeout=600)
        return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def write_apps(path, apps):
    with open(path, "w") as f:
        json.dump({"apps": apps}, f, indent=1)
    return path


def app(name, *, vector, coeff, layers="all"):
    return {"name": name, "op": "add_vector", "slot": "mlp.post", "layers": layers,
            "vector": vector, "coeff": coeff}
