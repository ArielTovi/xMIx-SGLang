"""Step-3c helpers: the apps of PLAN.md and the gated PyTorch reference."""

import contextlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "step3b"))

from common3b import (  # noqa: E402,F401
    MEDIAN,
    NUM_LAYERS,
    PROBES,
    PROMPTS,
    RUNS,
    STEP3_B,
    chat_ids,
    generate,
    load_hf,
    post_json,
    post_status,
    probe_tensors,
    server,
    slot_module,
)

APPS_DIR = os.path.join(HERE, "results", "apps")
APPS_JSON = os.path.join(APPS_DIR, "apps.json")
THRESHOLD_JSON = os.path.join(APPS_DIR, "threshold.json")
STEER_LAYERS = list(range(15, 24))
STEER_COEFF = 0.5 * MEDIAN["attention.post"]
GATE_PROBE, GATE_LAYER, GATE_CLS = "probe_a", 14, 0
VECTOR = os.path.join(STEP3_B, "s_attention_post.pt")


def cond(threshold, **over):
    return {"probe": GATE_PROBE, "layer": GATE_LAYER, "cls": GATE_CLS,
            "compare": "bigger_than", "threshold": threshold, **over}


def steer(name, *, threshold=None, layers=STEER_LAYERS, **cond_over):
    app = {"name": name, "op": "add_vector", "slot": "attention.post", "layers": layers,
           "vector": VECTOR, "coeff": STEER_COEFF}
    if threshold is not None:
        app["cond"] = cond(threshold, **cond_over)
    return app


def probe_apps():
    os.makedirs(APPS_DIR, exist_ok=True)
    apps = []
    for name, (slot, layers, _c, _ws, _bs) in PROBES.items():
        w, b = probe_tensors(name)
        wp, bp = os.path.join(APPS_DIR, f"{name}_w.pt"), os.path.join(APPS_DIR, f"{name}_b.pt")
        torch.save(w, wp)
        torch.save(b, bp)
        apps.append({"name": name, "op": "linear_probe", "slot": slot, "layers": layers,
                     "weights": wp, "bias": bp})
    return apps


def write_apps(path, apps):
    with open(path, "w") as f:
        json.dump({"apps": apps}, f, indent=1)
    return path


def make_apps(threshold):
    """PLAN.md's apps; steer_if comes first, before the probe it reads."""
    apps = [steer("steer_if", threshold=threshold), steer("steer_always")] + probe_apps()
    return write_apps(APPS_JSON, apps)


def threshold():
    return json.load(open(THRESHOLD_JSON))["threshold"]


@contextlib.contextmanager
def gated_reference(model, *, gate, t):
    """Read hooks for both probes and the gated steer_if write.

    gate: "own" (the reference's probe_a value > t), "always", "never", or a bool
    tensor [tokens]. Yields {probe: {layer: [tokens, classes]}, "gate": [tokens]}.
    """
    rec = {p: {} for p in PROBES}
    handles = []
    vec = torch.load(VECTOR).float().cuda()

    def reader(p, layer_id):
        w, b = (x.float().cuda() for x in probe_tensors(p))

        def fn(_m, _i, out):
            rec[p][layer_id] = torch.sigmoid(out[0].float() @ w.T + b)
        return fn

    def writer(_m, _i, out):
        if isinstance(gate, torch.Tensor):
            on = gate
        elif gate == "own":
            on = rec[GATE_PROBE][GATE_LAYER][:, GATE_CLS] > t
        else:
            on = torch.full((out.shape[1],), gate == "always", device=out.device)
        rec["gate"] = on
        steered = (out.float() + STEER_COEFF * vec).to(out.dtype)
        return torch.where(on[None, :, None], steered, out)

    for i, layer in enumerate(model.model.layers):
        for p, (slot, layers, *_rest) in PROBES.items():
            if i in layers:
                handles.append(slot_module(layer, slot).register_forward_hook(reader(p, i)))
        if i in STEER_LAYERS:
            handles.append(layer.self_attn.o_proj.register_forward_hook(writer))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def reference(model, ids, *, gate, t):
    """({probe: [layer][token][class]}, gate [tokens], probe_a gate values [tokens])."""
    with gated_reference(model, gate=gate, t=t) as rec:
        model(torch.tensor([ids], device="cuda"))
    vals = {p: torch.stack([rec[p][i] for i in sorted(rec[p])]) for p in PROBES}
    return vals, rec["gate"], rec[GATE_PROBE][GATE_LAYER][:, GATE_CLS]
