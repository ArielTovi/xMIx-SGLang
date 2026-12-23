"""Check C of PLAN.md: a conditional write and the prefix cache, and streaming."""

import importlib.util
import json
import os
import secrets

from transformers import AutoTokenizer

from common3c import APPS_JSON, EXP, HERE, post_json, post_status, server

# Step 3b's long shared prompt; its check_c shares this file's module name.
_spec = importlib.util.spec_from_file_location("step3b_check_c", os.path.join(EXP, "step3b", "check_c.py"))
_step3b_c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_step3b_c)
SYSTEM = _step3b_c.SYSTEM

OUT = os.path.join(HERE, "results", "check_c")
GEN = 8
LOGPROB_LIMIT = 0.05


def ask(prompt, apps, key):
    out = post_json("/generate", {
        "input_ids": prompt, "xmix_apps": apps, "return_logprob": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": GEN, "ignore_eos": True},
    }, key=key)
    meta = out["meta_info"]
    lp = meta["output_token_logprobs"]
    return {"cached": meta["cached_tokens"], "ids": [t for _, t, _ in lp],
            "logprobs": [x for x, _, _ in lp], "text": out["text"]}


def ask_stream(prompt, apps, key):
    status, body = post_status("/generate", {
        "input_ids": prompt, "xmix_apps": apps, "stream": True,
        "sampling_params": {"temperature": 0, "max_new_tokens": GEN, "ignore_eos": True},
    }, key=key)
    chunks = [json.loads(line[6:]) for line in body.splitlines()
              if line.startswith("data: {")]
    return status, (chunks[-1]["text"] if chunks else None), body[:300]


def main():
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM},
         {"role": "user", "content": "Describe a quiet morning in a small town."}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    key = secrets.token_hex(16)
    with server(apps_json=APPS_JSON, log_path=f"{OUT}/server.log",
                env_extra={"SGLANG_ADMIN_API_KEY": key}):
        post_status("/flush_cache", {}, key=key)
        rows = [ask(prompt, apps, key)
                for apps in (["steer_if"], ["steer_if"], [], ["steer_always"])]
        stream_status, stream_text, stream_head = ask_stream(prompt, ["steer_if"], key)
    cold, warm = rows[0], rows[1]
    lp_diff = max(abs(a - b) for a, b in zip(cold["logprobs"], warm["logprobs"]))
    res = {
        "prompt_tokens": len(prompt),
        "cached_tokens": [r["cached"] for r in rows],
        "texts": [r["text"] for r in rows],
        "warm_vs_cold_logprob_max": lp_diff,
        "C1": rows[0]["cached"] == 0,
        "C2": (warm["cached"] >= 0.9 * len(prompt) and warm["ids"] == cold["ids"]
               and lp_diff <= LOGPROB_LIMIT),
        "C3": rows[2]["cached"] == 0,
        "C4": rows[3]["cached"] == 0,
        "stream_status": stream_status,
        "stream_text": stream_text,
        "stream_head": stream_head,
        "C5": stream_status == 200 and stream_text == cold["text"],
    }
    res["C"] = all(res[k] for k in ("C1", "C2", "C3", "C4", "C5"))
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
