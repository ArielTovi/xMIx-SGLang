"""Step-4 helpers: the tensors and .xmix programs of PLAN.md, and the compile call."""

import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "step3c"))

from common3c import (  # noqa: E402,F401
    PROBES,
    PROMPTS,
    RUNS,
    STEP3_B,
    chat_ids,
    generate,
    load_hf,
    probe_tensors,
    server,
    slot_module,
)

PY = os.path.expanduser("~/venvs/sglang-volta/bin/python")
RESULTS = os.path.join(HERE, "results")
TENSORS = os.path.join(RESULTS, "tensors")
PROGRAMS = os.path.join(RESULTS, "programs")
COMPILED = os.path.join(RESULTS, "compiled")
T = 0.25704994797706604  # step 3c's threshold
P1_LAYERS = list(range(15, 24))
P2_LAYERS = list(range(15, 23))  # .layer[15:22], inclusive as in xMIx
P3_LAYERS = list(range(5, 13))  # .layer[5:12]
P2_SCALES, P2_INDICES, P2_N = [2.0, -3.0, 9.0], [2, 0, 1], 2
P3_COEFF = 1.5


def library():
    v0 = torch.load(os.path.join(STEP3_B, "s_attention_post.pt")).float()
    vs = [v0 / v0.norm()]
    for seed in (40, 41):
        v = torch.randn(896, generator=torch.Generator().manual_seed(seed))
        vs.append(v / v.norm())
    return torch.stack(vs).half()


def make_tensors():
    os.makedirs(TENSORS, exist_ok=True)
    lib = library()
    wa, ba = probe_tensors("probe_a")
    wb, bb = probe_tensors("probe_b")
    out = {"lib": lib, "v1": lib[1].clone(), "cond_w": wa[0].clone(), "cond_b": ba[0].clone(),
           "probe_w": wb, "probe_b": bb}
    for name, t in out.items():
        torch.save(t, os.path.join(TENSORS, f"{name}.pt"))
    return out


def _t(name):
    return repr(os.path.join(TENSORS, f"{name}.pt"))


def programs():
    """PLAN.md's four programs, in xMIx's example forms."""
    p1_layers = ", ".join(map(str, P1_LAYERS))
    return {
        "p1": f'''#model: qwen
arg1 = torch.load({_t("lib")})
cond_arg1 = torch.load({_t("cond_w")})
_cond_bias = torch.load({_t("cond_b")})
cond_arg2 = {T!r}
m.write(SteeringVector(arg1).run).layers([{p1_layers}]).submodule("attention.post").cond(LinearProbe.biggerThan(cond_arg1,cond_arg2).layer([14]).submodule("attention.post"))
''',
        "p2": f'''#model: qwen
MAX_VECS=3
lib = torch.load({_t("lib")}).to(self.model_config.dtype)
scales = torch.tensor({P2_SCALES},dtype=self.model_config.dtype)
self.scales_across_all_tokens = scales.repeat(2048,1)
steering_vec_indices = torch.tensor({P2_INDICES},dtype=torch.int32)
self.indices_across_all_tokens = steering_vec_indices.repeat(2048,1)
self.num_of_vecs_across_all_tokens = torch.full((2048,), {P2_N}, dtype=torch.int32)
self.steer_instance = SteeringVectorAdder(r = lib, scales=self.scales_across_all_tokens,
                                          vec_indices=  self.indices_across_all_tokens,
                                          n_vecs_per_token=self.num_of_vecs_across_all_tokens)
m.write(self.steer_instance.run).layer[15:22].submodule("mlp.post")
''',
        "p3": f'''self.r_7 = torch.load({_t("v1")})
self.scalar_7 = torch.tensor([{P3_COEFF}],dtype=self.model_config.dtype)
self.kl_than_steer = SteeringVectorScaledAdder(r=self.r_7,coeff=self.scalar_7,max_tokens=2048)
m.write(self.kl_than_steer.run).layer[5:12].submodule("norm.pre_mlp")
''',
        "p4": f'''self.truth_probe_weight = torch.load({_t("probe_w")})
self.truth_probe_bias = torch.load({_t("probe_b")})
self.truth_probe = LinearProbe(max_tokens = 2048, weights= self.truth_probe_weight, bias = self.truth_probe_bias)
m.read(self.truth_probe.run).layer("all").submodule("mlp.post")
''',
    }


def write_programs():
    os.makedirs(PROGRAMS, exist_ok=True)
    paths = []
    for name, text in programs().items():
        path = os.path.join(PROGRAMS, f"{name}.xmix")
        with open(path, "w") as f:
            f.write(text)
        paths.append(path)
    return paths


def compile_cli(paths, out_dir, dtype="float16", extra=()):
    """Run the compiler CLI; returns (exit code, stdout, stderr)."""
    cmd = [PY, "-m", "sglang.srt.xmix.compile", *paths, "--model-path",
           "Qwen/Qwen2.5-0.5B-Instruct", "--dtype", dtype, "-o", out_dir, *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))
    return r.returncode, r.stdout, r.stderr


def build():
    make_tensors()
    code, out, err = compile_cli(write_programs(), COMPILED)
    if code != 0:
        raise RuntimeError(err)
    return json.load(open(os.path.join(COMPILED, "apps.json")))
