"""Step-3b helpers: the apps of PLAN.md and the PyTorch read reference."""

import contextlib
import importlib.util
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "step2"))

from common2 import generate, post_json, post_status  # noqa: E402,F401
from common import CHECK_PROMPTS, chat_ids, load_hf, post, server  # noqa: E402,F401

STEP3_B = os.path.join(EXP, "step3", "results", "check_b")
APPS_DIR = os.path.join(HERE, "results", "apps")
APPS_JSON = os.path.join(APPS_DIR, "apps.json")
MEDIAN = {"attention.post": 3.2214720249176025, "mlp.post": 6.495843172073364}
NUM_LAYERS = 24
PROBES = {
    # name: (slot, layers, classes, weight seed, bias seed)
    "probe_a": ("attention.post", [2, 14, 22], 2, 20, 22),
    "probe_b": ("mlp.post", list(range(NUM_LAYERS)), 1, 21, 23),
}
STEER_COEFF = 0.25 * MEDIAN["attention.post"]
RUNS = {"default": [], "chunked_mixed": ["--chunked-prefill-size", "16", "--enable-mixed-chunk"]}


def _step3_extra_prompts():
    spec = importlib.util.spec_from_file_location("step3_check_b", os.path.join(EXP, "step3", "check_b.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EXTRA_PROMPTS


PROMPTS = CHECK_PROMPTS + _step3_extra_prompts()


def probe_tensors(name):
    slot, _layers, classes, wseed, bseed = PROBES[name]
    g = torch.Generator().manual_seed(wseed)
    w = (torch.randn(classes, 896, generator=g) * 2 / MEDIAN[slot]).half()
    g = torch.Generator().manual_seed(bseed)
    b = (0.5 * torch.randn(classes, generator=g)).half()
    return w, b


def make_apps():
    """Write the PLAN.md apps; steer_attn first, so the file order puts a write before a read."""
    os.makedirs(APPS_DIR, exist_ok=True)
    apps = [{
        "name": "steer_attn", "op": "add_vector", "slot": "attention.post", "layers": "all",
        "vector": os.path.join(STEP3_B, "s_attention_post.pt"), "coeff": STEER_COEFF,
    }]
    for name, (slot, layers, _c, _ws, _bs) in PROBES.items():
        w, b = probe_tensors(name)
        wp, bp = os.path.join(APPS_DIR, f"{name}_w.pt"), os.path.join(APPS_DIR, f"{name}_b.pt")
        torch.save(w, wp)
        torch.save(b, bp)
        apps.append({"name": name, "op": "linear_probe", "slot": slot, "layers": layers,
                     "weights": wp, "bias": bp})
    with open(APPS_JSON, "w") as f:
        json.dump({"apps": apps}, f, indent=1)
    return APPS_JSON


def slot_module(layer, slot):
    return {"attention.post": layer.self_attn.o_proj, "mlp.post": layer.mlp}[slot]


@contextlib.contextmanager
def read_reference(model, *, probes, steer, read_after_write=False):
    """Hooks that record each probe's values and optionally add steer_attn.

    Yields {probe: {layer: [tokens, classes] fp32}}; a forward fills it.
    """
    recorded = {p: {} for p in probes}
    handles = []
    vec = torch.load(os.path.join(STEP3_B, "s_attention_post.pt")).float().cuda()

    def reader(p, layer_id):
        w, b = (t.float().cuda() for t in probe_tensors(p))

        def fn(_m, _i, out):
            recorded[p][layer_id] = torch.sigmoid(out[0].float() @ w.T + b)
        return fn

    def writer(_m, _i, out):
        return (out.float() + STEER_COEFF * vec).to(out.dtype)

    for i, layer in enumerate(model.model.layers):
        mod = layer.self_attn.o_proj
        reads_here = [(p, slot_module(layer, PROBES[p][0])) for p in probes if i in PROBES[p][1]]
        attn_reads = [(p, m) for p, m in reads_here if m is mod]
        if not read_after_write:
            handles += [m.register_forward_hook(reader(p, i)) for p, m in attn_reads]
        if steer:
            handles.append(mod.register_forward_hook(writer))
        if read_after_write:
            handles += [m.register_forward_hook(reader(p, i)) for p, m in attn_reads]
        handles += [m.register_forward_hook(reader(p, i)) for p, m in reads_here if m is not mod]
    try:
        yield recorded
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def reference_values(model, ids, *, probes, steer, read_after_write=False):
    """{probe: [layer][token][class]} for the token ids, layers ascending."""
    with read_reference(model, probes=probes, steer=steer, read_after_write=read_after_write) as rec:
        model(torch.tensor([ids], device="cuda"))
    return {p: torch.stack([rec[p][i] for i in sorted(rec[p])]) for p in probes}
