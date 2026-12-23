"""Step-4b helpers: the tensors and .xmix programs of PLAN.md, and the PyTorch reference."""

import contextlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "step4"))

from common4 import (  # noqa: E402,F401
    P2_INDICES,
    P2_N,
    P2_SCALES,
    PROMPTS,
    RUNS,
    chat_ids,
    compile_cli,
    generate,
    library,
    load_hf,
    probe_tensors,
    server,
)

from sglang.srt.xmix.dsl.eol import EOL_TENSOR  # noqa: E402

RESULTS = os.path.join(HERE, "results")
TENSORS = os.path.join(RESULTS, "tensors")
PROGRAMS = os.path.join(RESULTS, "programs")
COMPILED = os.path.join(RESULTS, "compiled")
T_C_JSON = os.path.join(RESULTS, "t_c.json")
SUFFIX = "\n\nAnswer in two short paragraphs."
HIDDEN, NUM_LAYERS = 896, 24
Q1_LAYERS = list(range(NUM_LAYERS))
Q2_LAYERS = list(range(15, 23))  # .layer[15:22], inclusive as in xMIx
Q2_COND_LAYER = 12
Q3_LAYER = 13
Q4_LAYERS = list(range(15, 23))
EOL = set(EOL_TENSOR)


def make_tensors():
    os.makedirs(TENSORS, exist_ok=True)
    lib = library()
    w5, b5 = probe_tensors("probe_b")
    p = torch.randn(HIDDEN, HIDDEN, generator=torch.Generator().manual_seed(50)) / HIDDEN**0.5
    noise = torch.randn(HIDDEN, HIDDEN, generator=torch.Generator().manual_seed(51))
    w = (0.9 * torch.eye(HIDDEN) + 0.05 * noise / HIDDEN**0.5).half()
    out = {"lib": lib, "r1": (4 * lib[1].float()).half(), "r2": lib[2].clone(), "P": p,
           "W": w, "b": (0.5 * lib[2].float()).half(), "probe_w": w5, "probe_b": b5}
    for name, t in out.items():
        torch.save(t, os.path.join(TENSORS, f"{name}.pt"))
    return out


def _t(name):
    return repr(os.path.join(TENSORS, f"{name}.pt"))


def programs(t_c):
    """PLAN.md's five programs, in xMIx's example forms."""
    return {
        "q1": f'''self.vec_indices = torch.full((2048,),1, dtype=torch.int32, device=self.device)
self.arbitrary_vector = torch.load({_t("r1")}).to(self.model_config.dtype)
self.steer_refusal_vec = SteeringVectorDotSubtractNormalized(hidden_size = self.model_config.hidden_size, max_tokens = 2048,
    steering_vector = self.arbitrary_vector, vec_indices = self.vec_indices, dtype = self.model_config.dtype, device = self.device)
m.write(self.steer_refusal_vec.run).layer("all").submodule("mlp.post")
''',
        "q2": f'''self.vec_indices = torch.full((2048,),1, dtype=torch.int32, device=self.device)
self.arbitrary_vector = torch.load({_t("r2")}).to(self.model_config.dtype)
self.steer_refusal_vec = SteeringVectorDotSubtractNormalized(hidden_size = self.model_config.hidden_size, max_tokens = 2048,
                   steering_vector = self.arbitrary_vector, vec_indices = self.vec_indices, dtype = self.model_config.dtype, device = self.device)
self.condition_projector = torch.load({_t("P")})
self.cosine_similarity_instance = CondProjCosSim(condition_projector= self.condition_projector , threshold={t_c!r}, max_tokens = 2048)

m.write(self.steer_refusal_vec.run).layer[15:22].submodule("mlp.post").cond(self.cosine_similarity_instance.gates("vec_indices").layer([{Q2_COND_LAYER}]).submodule("mlp.post"))
''',
        "q3": f'''self.vec_indices = torch.full((2048,),1, dtype=torch.int32, device=self.device)
self.w6 = torch.load({_t("W")})
self.b6 = self.fc1_bias = torch.load({_t("b")})
self.linear_steer = SteeringLinear(W =self.w6, b = self.b6, vec_indices = self.vec_indices, max_tokens = 2048)
m.write(self.linear_steer.run).layer([{Q3_LAYER}]).submodule("mlp.post")
''',
        "q4": f'''#model: qwen
MAX_VECS=3
self.combined_tensor = torch.load({_t("lib")})
scales = torch.tensor({P2_SCALES},device=self.device,dtype=self.model_config.dtype)
self.scales_across_all_tokens = scales.repeat(2048,1)
steering_vec_indices = torch.tensor({P2_INDICES},device=self.device,dtype=torch.int32)
self.indices_across_all_tokens = steering_vec_indices.repeat(2048,1)
self.num_of_vecs_across_all_tokens = torch.full((2048,), {P2_N}, device=self.device, dtype=torch.int32)
self.steer_instance = SteeringVectorAdder(r = self.combined_tensor, scales=self.scales_across_all_tokens,
                                          vec_indices=  self.indices_across_all_tokens,
                                          n_vecs_per_token=self.num_of_vecs_across_all_tokens)

#token_detector: init
from vllm.utils.look_for_eol_func import EOL_TENSOR
self.token_detector = EOLTokenDetector(eol_token_ids=EOL_TENSOR,vocab_size= self.vocab_size)
#token_detector: end

m.write(self.steer_instance.run).layer[15:22].submodule("mlp.post").cond(self.token_detector.gates("input_map").layer("model"))
''',
        "q5": f'''self.truth_probe_weight = torch.load({_t("probe_w")})
self.truth_probe_bias = torch.load({_t("probe_b")})
self.truth_probe = LinearProbe(max_tokens = 2048, weights= self.truth_probe_weight, bias = self.truth_probe_bias)
m.read(self.truth_probe.run).layer("all").submodule("mlp.post")
''',
    }


def prompt_ids():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return [chat_ids(tok, p + SUFFIX) for p in PROMPTS]


def tensors():
    t = {n: torch.load(os.path.join(TENSORS, f"{n}.pt")).cuda()
         for n in ("lib", "r1", "r2", "P", "W", "b", "probe_w", "probe_b")}
    # xMIx's formulas, written from its class definitions, not from the compiler.
    t["u1"] = t["r1"] / t["r1"].norm()
    t["u2"] = t["r2"] / t["r2"].norm()
    lib = t["lib"].float()
    t["delta4"] = sum(P2_SCALES[v] * lib[P2_INDICES[v]] for v in range(P2_N))
    return t


def cos_score(x, p):
    y = torch.tanh(x.float() @ p.T)
    xf = x.float()
    return (xf * y).sum(-1) / (xf.norm(dim=-1) * y.norm(dim=-1) + 1e-8)


def project_out(x, u):
    d = (x.float() @ u.float()).to(x.dtype)
    return x - d[..., None] * u


@contextlib.contextmanager
def reference_hooks(model, t, *, writes, cos_gate=None, eol_rows=None):
    """``writes`` is the group's write apps in file order; reads run before writes."""
    rec = {"q5": {}, "q2.cond": {}}
    handles = []

    def at_mlp(i):
        def fn(_m, _inp, out):
            rec["q5"][i] = torch.sigmoid(out.float() @ t["probe_w"].float().T + t["probe_b"].float())[0]
            if i == Q2_COND_LAYER:
                rec["q2.cond"][i] = cos_score(out, t["P"])[0][:, None]
            x = out
            if "q1" in writes:
                x = project_out(x, t["u1"])
            if "q2" in writes and i in Q2_LAYERS:
                x = torch.where(cos_gate[None, :, None], project_out(x, t["u2"]), x)
            if "q3" in writes and i == Q3_LAYER:
                x = x @ t["W"].T + t["b"]
            if "q4" in writes and i in Q4_LAYERS:
                x = torch.where(eol_rows[None, :, None], (x.float() + t["delta4"]).to(x.dtype), x)
            return x
        return fn

    for i, layer in enumerate(model.model.layers):
        handles.append(layer.mlp.register_forward_hook(at_mlp(i)))
    try:
        yield rec
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def reference(model, t, ids, *, writes=(), cos_gate=None):
    eol_rows = torch.tensor([i in EOL for i in ids], device="cuda")
    with reference_hooks(model, t, writes=writes, cos_gate=cos_gate, eol_rows=eol_rows) as rec:
        model(torch.tensor([ids], device="cuda"))
    return {k: torch.stack([v[i] for i in sorted(v)]) for k, v in rec.items() if v}


@torch.no_grad()
def threshold_t_c(model, t, ids_list):
    """PLAN.md's t_c: median of the unsteered cos score at layer 12 mlp.post, prompt tokens."""
    scores = [reference(model, t, ids)["q2.cond"].flatten() for ids in ids_list]
    return float(torch.cat(scores).median())


def build():
    from common4 import load_hf as _load

    make_tensors()
    _tok, model = _load()
    t_c = threshold_t_c(model, tensors(), prompt_ids())
    json.dump({"t_c": t_c}, open(T_C_JSON, "w"))
    os.makedirs(PROGRAMS, exist_ok=True)
    paths = []
    for name, text in programs(t_c).items():
        path = os.path.join(PROGRAMS, f"{name}.xmix")
        with open(path, "w") as f:
            f.write(text)
        paths.append(path)
    code, _out, err = compile_cli(paths, COMPILED)
    if code != 0:
        raise RuntimeError(err)
    apps = json.load(open(os.path.join(COMPILED, "apps.json")))
    print("t_c", t_c, [a["name"] for a in apps["apps"]])
    return apps
