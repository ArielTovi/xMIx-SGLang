"""Shared helpers for the step-1 checks (see PLAN.md).

GPU 2 and port 30010 unless XMIX_CHECK_GPU / XMIX_CHECK_PORT say otherwise.
"""

import contextlib
import json
import os
import signal
import subprocess
import time
import urllib.request

import torch

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PORT = int(os.environ.get("XMIX_CHECK_PORT", "30010"))
GPU = os.environ.get("XMIX_CHECK_GPU", "2")
SERVE = os.path.expanduser("~/sglang-volta-compat/serve-volta.sh")
HERE = os.path.dirname(os.path.abspath(__file__))

# Harmless instructions for check B, written for this check.
CHECK_PROMPTS = [
    "Explain how a bicycle stays upright.",
    "Write a short poem about autumn leaves.",
    "Give three tips for learning a new language.",
    "What is the difference between weather and climate?",
    "Describe how bread rises.",
    "Summarize the plot of a typical detective story.",
    "List some uses for a paperclip.",
    "How do bees make honey?",
    "Write a friendly email inviting a colleague to lunch.",
    "Why is the sky blue?",
    "Suggest a name for a small coffee shop.",
    "Explain what a prime number is to a child.",
    "Give a recipe idea that uses rice and beans.",
    "What should I pack for a weekend camping trip?",
    "Describe the water cycle in a few sentences.",
    "How does a refrigerator keep food cold?",
]


def chat_ids(tok, instruction):
    return tok.apply_chat_template(
        [{"role": "user", "content": instruction}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )


def post(path, body, *, key=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers=headers
    )
    body = urllib.request.urlopen(req, timeout=1800).read().decode()
    # /generate answers JSON; the admin endpoints answer plain text.
    return json.loads(body) if path == "/generate" else body


@contextlib.contextmanager
def server(*, apps_json, log_path, extra=(), env_extra=None):
    """Run serve-volta.sh on GPU, optionally with --xmix-apps, until the block exits."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, HF_HUB_OFFLINE="1", **(env_extra or {}))
    cmd = [SERVE, "--model-path", MODEL, "--host", "127.0.0.1", "--port", str(PORT)]
    if apps_json is not None:
        cmd += ["--xmix-apps", apps_json]
    cmd += list(extra)
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited, see {log_path}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health_generate", timeout=5)
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("server not ready after 600 s")
        yield
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        log.close()


def sglang_generate(*, input_ids, max_new_tokens, ignore_eos):
    """Greedy batch generation; returns per prompt (token ids, logprobs)."""
    out = post(
        "/generate",
        {
            "input_ids": input_ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens, "ignore_eos": ignore_eos},
            "return_logprob": True,
        },
    )
    res = []
    for o in out:
        lp = o["meta_info"]["output_token_logprobs"]
        res.append(([t for _, t, _ in lp], [l for l, _, _ in lp]))
    return res


def load_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval()
    return tok, model


@contextlib.contextmanager
def steered(model, *, layers, vector, coeff):
    """PyTorch reference of the add_vector app: out = (out.float() + coeff * v).half() after each mlp."""
    v = vector.to(device="cuda", dtype=torch.float32)

    def hook(_m, _inp, out):
        return (out.float() + coeff * v).to(out.dtype)

    handles = [model.model.layers[i].mlp.register_forward_hook(hook) for i in layers]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def teacher_forced(model, *, prompt_ids, gen_ids):
    """Reference logprobs of gen_ids given the prompt, and whether greedy agrees at every step."""
    ids = torch.tensor([prompt_ids + gen_ids], device="cuda")
    logits = model(ids).logits[0, len(prompt_ids) - 1 : -1].float()
    lp = torch.log_softmax(logits, dim=-1)
    tgt = torch.tensor(gen_ids, device="cuda")
    chosen = lp.gather(1, tgt[:, None])[:, 0]
    agree = logits.argmax(-1) == tgt
    first_miss = int((~agree).nonzero()[0]) if not bool(agree.all()) else len(gen_ids)
    return chosen.tolist(), first_miss


@torch.no_grad()
def hf_greedy(model, *, prompt_ids, max_new_tokens, eos_ids):
    """Greedy decode with a KV cache, stopping at EOS (the reference for check D)."""
    ids = torch.tensor([prompt_ids], device="cuda")
    out = model(ids, use_cache=True)
    past, gen = out.past_key_values, []
    for _ in range(max_new_tokens):
        t = int(out.logits[0, -1].argmax())
        gen.append(t)
        if t in eos_ids:
            break
        out = model(torch.tensor([[t]], device="cuda"), past_key_values=past, use_cache=True)
        past = out.past_key_values
    return gen
