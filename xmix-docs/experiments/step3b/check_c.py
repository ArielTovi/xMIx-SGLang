"""Checks C2 (prefix cache) and C3 (streaming refusal) of PLAN.md."""

import json
import os
import secrets

import torch
from transformers import AutoTokenizer

from common3b import HERE, generate, make_apps, post_status, server

OUT = os.path.join(HERE, "results", "check_c")
GEN = 8
SYSTEM = " ".join(
    f"Rule {i}: answer briefly, stay polite, and say when you are unsure about a fact."
    for i in range(1, 21)
)


def ask(prompt, apps, key):
    gen, _, meta = generate(input_ids=prompt, xmix_apps=apps, max_new_tokens=GEN,
                            ignore_eos=True, key=key)[0]
    return meta["cached_tokens"], meta.get("xmix_read:probe_b")


def main():
    os.makedirs(OUT, exist_ok=True)
    apps = make_apps()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": "Describe a quiet morning in a small town."}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    key = secrets.token_hex(16)
    rows = []
    with server(apps_json=apps, log_path=f"{OUT}/server.log",
                env_extra={"SGLANG_ADMIN_API_KEY": key}):
        post_status("/flush_cache", {}, key=key)
        for apps_ in ([], ["probe_b"], []):
            rows.append(ask(prompt, apps_, key))
        post_status("/flush_cache", {}, key=key)
        for apps_ in (["probe_b"], []):
            rows.append(ask(prompt, apps_, key))
        stream_read = post_status("/generate", {"input_ids": prompt, "xmix_apps": ["probe_b"],
                                                "stream": True,
                                                "sampling_params": {"max_new_tokens": 4}}, key=key)
        stream_write = post_status("/generate", {"input_ids": prompt, "xmix_apps": ["steer_attn"],
                                                 "stream": True,
                                                 "sampling_params": {"max_new_tokens": 4}}, key=key)
    cached = [c for c, _ in rows]
    warm, cold = rows[1][1], rows[3][1]
    diff = float((torch.tensor(warm) - torch.tensor(cold)).abs().max())
    big = 0.9 * len(prompt)
    res = {
        "prompt_tokens": len(prompt),
        "cached_tokens": cached,
        "probe_b_warm_vs_cold_max": diff,
        "C2_1": cached[0] == 0,
        "C2_2": cached[1] == 0 and diff <= 1e-3,
        "C2_3": cached[2] >= big,
        "C2_4": cached[4] >= big,
        "stream_read": stream_read[0],
        "stream_read_body": stream_read[1][:300],
        "stream_write": stream_write[0],
        "C3": stream_read[0] == 400 and stream_write[0] == 200,
    }
    res["C2"] = all(res[k] for k in ("C2_1", "C2_2", "C2_3", "C2_4"))
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
