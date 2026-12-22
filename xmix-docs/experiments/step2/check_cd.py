"""Checks C (prefix cache) and D (refused requests) of PLAN.md."""

import json
import os
import secrets

import torch

from common2 import HERE, generate, post_json, post_status
from common import load_hf, server

OUT = os.path.join(HERE, "results", "check_cd")
APPS = os.path.join(HERE, "results", "check_b", "apps.json")
GEN = 32
SYSTEM = " ".join(
    f"Rule {i}: answer briefly, stay polite, and say when you are unsure about a fact."
    for i in range(1, 21)
)
SEQUENCE = [
    [], ["rand_all"], [], ["rand_all"], ["rand_all_b"],
    ["rand_all_b", "rand_all"], ["rand_all", "rand_all_b"],
]


def main():
    os.makedirs(OUT, exist_ok=True)
    tok, model = load_hf()
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": "Describe a quiet morning in a small town."}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    del model
    torch.cuda.empty_cache()
    key = secrets.token_hex(16)
    env = {"SGLANG_ADMIN_API_KEY": key}
    res = {"prompt_tokens": len(prompt), "rows": []}

    with server(apps_json=APPS, log_path=f"{OUT}/server_main.log", env_extra=env):
        post_status("/flush_cache", {}, key=key)
        for names in SEQUENCE:
            gen, _, meta = generate(input_ids=prompt, xmix_apps=names, max_new_tokens=GEN,
                                    ignore_eos=True, key=key)[0]
            res["rows"].append({"apps": names, "cached_tokens": meta["cached_tokens"], "tokens": gen})
        res["D1"] = post_status("/generate", {"input_ids": prompt, "xmix_apps": ["nope"],
                                              "sampling_params": {"max_new_tokens": 4}}, key=key)
        res["D1_after"] = len(generate(input_ids=prompt, xmix_apps=[], max_new_tokens=4,
                                       ignore_eos=True, key=key)[0][0])
    with server(apps_json=APPS, log_path=f"{OUT}/server_cold.log"):
        res["cold_rand_all"] = generate(input_ids=prompt, xmix_apps=["rand_all"],
                                        max_new_tokens=GEN, ignore_eos=True)[0][0]
    with server(apps_json=None, log_path=f"{OUT}/server_plain.log"):
        res["D2"] = post_status("/generate", {"input_ids": prompt, "xmix_apps": ["rand_all"],
                                              "sampling_params": {"max_new_tokens": 4}})

    r = res["rows"]
    t = [row["tokens"] for row in r]
    c = [row["cached_tokens"] for row in r]
    big = 300
    res["C"] = {
        "row1": c[0] == 0,
        "row2": c[1] == 0 and t[1] != t[0],
        "row3": c[2] >= big and t[2] == t[0],
        "row4": c[3] >= big and t[3] == t[1],
        "row5": c[4] == 0 and t[4] != t[1],
        "row6": c[5] == 0,
        "row7": c[6] >= big and t[6] == t[5],
        "cold_equals_row2": res["cold_rand_all"] == t[1],
    }
    res["C_pass"] = all(res["C"].values())
    res["D1_pass"] = res["D1"][0] == 400 and "nope" in res["D1"][1] and res["D1_after"] == 4
    res["D2_pass"] = res["D2"][0] == 400
    res["texts"] = [tok.decode(x) for x in t]
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("prompt_tokens", "C", "C_pass", "D1", "D1_pass", "D2", "D2_pass")}, indent=1))
    print("cached_tokens", c)


if __name__ == "__main__":
    main()
