# Step 4 checks: plan and expected results

Written and committed **before** running any step-4 check. Results are
compared only against the expectations below.

Setup as in steps 1 to 3c: `Qwen/Qwen2.5-0.5B-Instruct`, served in fp16,
`~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on. For 2026-12-23 only,
GPUs 0 and 1 may also be used, so B's two runs go side by side.

## What step 4 adds

xMIx's `.xmix` language, compiled offline into the apps file the server
already reads. Decisions (2026-12-23): offline CLI to JSON; the preamble runs
as real Python, as in xMIx; core ops now, the rest in step 4b; per-token
tables must hold one row repeated.

- **Front end:** xMIx's parser, IR, errors and the parts of its SPEC the
  parser reads, ported from `~/xMIx` commit a129222 into
  `sglang/srt/xmix/dsl/`. The same files are accepted, giving the same IR or
  the same located error. Changes: msgspec structs instead of dataclasses;
  no "no bridge builder" warning for `biggerThan`, because we provide the
  bridge. The submodules stay xMIx's three (`attention.post`, `mlp.post`,
  `norm.pre_mlp`); `norm.pre_attn` stays reachable from JSON apps only.
  (Amended before any run: the first version added `norm.pre_attn` to the
  language, which would change the language and its error messages.)
  xMIx's `codegen` and `apply` are not ported: slots replace source splicing.
- **Back end:** `python -m sglang.srt.xmix.compile a.xmix [b.xmix ...]
  --model-path M --dtype D -o DIR`:
  1. parses each file;
  2. runs its preamble (the file minus its `m.` statements, so errors keep
     their line numbers) on the CPU. In scope: `torch`; `self` with
     `hidden_size`, `vocab_size`, `device` ("cpu") and
     `model_config.{hidden_size, dtype}`; the xMIx class names, as recording
     stand-ins with xMIx's constructor signatures. `--define NAME=FILE.pt` or
     `NAME=NUMBER` supplies free names such as `arg1`;
  3. lowers each statement to an app, saves its tensors in DIR, and writes
     `DIR/apps.json`, which records the dtype. The server refuses an apps file
     whose dtype differs from its own.
- **Lowering:**

  | xMIx | app |
  |---|---|
  | `m.write(SteeringVector(arg1).run)` | `add_vector`, vector = sum of `arg1`'s rows (scales 1), as the codegen's synthesized `SteeringVectorAdder` |
  | `m.write(x.run)`, `x = SteeringVectorAdder(r, scales, vec_indices, n_vecs_per_token)` | `add_vector`, vector = sum over v < n of `scales[0, v] * r[vec_indices[0, v]]`, in fp32 |
  | `m.write(x.run)`, `x = SteeringVectorScaledAdder(r, coeff)` | `add_vector`, vector `r`, coeff = `coeff` rounded to `r`'s dtype (xMIx stores it so) |
  | `m.read(x.run)`, `x = LinearProbe(weights, bias)` | `linear_probe` |
  | `.cond(LinearProbe.biggerThan(w, t).layer([L]).submodule(S))` | a hidden `linear_probe` app `<name>.cond` (weights `w`, bias `_cond_bias`, at S, layer L) and step 3c's `cond` (class 0, `bigger_than`, `t`) |
  | anything else (`SteeringVectorDotSubtractNormalized`, `SteeringLinear`, `CondProjCosSim`, `EOLTokenDetector`) | refused: "step 4b" |

  Names: the file stem for a one-statement file, else `<stem>.<i>`.
- **One deliberate difference:** in xMIx, `SteeringVectorAdder.input_map`
  starts at zero, so a `SteeringVectorAdder` without a condition never
  steers. Ours steers every token of the requests that name it, which is
  what the statement says.
- The lowered apps are ordinary step-3 and 3c apps: no new kernel, so no new
  cost check.

## Programs

Tensors are made by the check and saved under `results/tensors/` (fp16 unless
noted). `v0` is step 3's `attention.post` vector (norm 1); `v1` and `v2` are
`randn(896)` with seeds 40 and 41, scaled to norm 1; `lib` stacks
`[v0, v1, v2]`.

- `p1.xmix`, steer.xmix's form: `arg1 = lib`; `cond_arg1 = probe_a weights
  class 0` and `_cond_bias = probe_a bias class 0` (step 3b's);
  `cond_arg2 = t` (step 3c's, 0.25705).
  `m.write(SteeringVector(arg1).run).layers([15, ..., 23]).submodule("attention.post")`
  `.cond(LinearProbe.biggerThan(cond_arg1, cond_arg2).layer([14]).submodule("attention.post"))`.
- `p2.xmix`, app2's form without its EOL condition: a `SteeringVectorAdder`
  with `r = lib`, `scales = tensor([2.0, -3.0, 9.0]).repeat(2048, 1)`,
  `vec_indices = tensor([2, 0, 1]).repeat(2048, 1)`, `n_vecs_per_token =
  full((2048,), 2)`, so the vector is `2 v2 - 3 v0` (the 9.0 is past n).
  `m.write(self.steer_instance.run).layer[15:22].submodule("mlp.post")`.
- `p3.xmix`, app7's form: `SteeringVectorScaledAdder(r=v1, coeff=1.5)` at
  `.layer[5:12].submodule("norm.pre_mlp")`.
- `p4.xmix`, app4's form: `LinearProbe(weights=probe_b's weights,
  bias=probe_b's bias)`, `m.read(self.truth_probe.run).layer("all")
  .submodule("mlp.post")`.

All four compile together with `--dtype float16`: apps `p1`, `p1.cond`,
`p2`, `p3`, `p4`.

## B. Served values against PyTorch

Each of the 24 prompts (step 3's) is sent once per group, all 96 requests in
one batch:

| group | `xmix_apps` |
|---|---|
| g0 | `["p4"]` |
| g1 | `["p1", "p1.cond", "p4"]` |
| g2 | `["p2", "p4"]` |
| g3 | `["p3", "p4"]` |

Greedy, 16 tokens, `ignore_eos`. Reference: the HF model, teacher-forced,
with hooks written from xMIx's class definitions and the check's own tensors.
It does not use the compiler's output. Reads are `sigmoid(x.float() @ W.T +
b)`. Writes are `(x.float() + delta).half()` with `delta` in fp32: the sum
of `lib`'s rows for g1, gated per row by SGLang's own `p1.cond` decision as
in step 3c; `2 v2 - 3 v0` for g2; `1.5 v1` for g3, on the
`post_attention_layernorm` output.

Pass if, in both runs:
- B1: `p4` is `[24][prompt_len + 15][1]` and `p1.cond` is
  `[1][prompt_len + 15][1]`.
- B2: per group, mean |SGLang - reference| of `p4` (and of `p1.cond` in
  g1) is at most 0.005, max at most 0.05 (step 3b's limits).
- B3: g1's gate (SGLang `p1.cond` > `t`) is on for 20% to 80% of tokens, and
  agrees with the reference's own decision except within 0.01 of `t`.
- B4 (each write is visible): for g1, g2 and g3, `p4` at the layers from
  the write's first layer on is at least 0.02 in mean distance from the
  unsteered reference.

Run 1 is the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`.

## C. Lowering against xMIx's own classes (GPU, no server)

xMIx's `write_activations.py` and `read_activations.py` are loaded from their
path, unchanged, as in the parity check. The same inputs go through xMIx's
object, built as the preamble builds it, and through our compiled app's hook
(`add_vector_masked` with the compiled vector and coeff, or our
`LinearProbe`). Rows 1, 7 and 128; hidden 896; fp16 and bf16. xMIx's
`SteeringVectorAdder` gets `input_map = 1` on every row.

- C1: `SteeringVectorAdder` with 1 or 2 summed vectors: bit-identical. With 3
  or 4: at most 1 ulp of x's dtype, from the fp32 summation order (xMIx
  reduces in Triton, we sum once on the CPU). The count of 1-ulp elements is
  reported.
- C2: `SteeringVectorScaledAdder`: at most 2 ulp. xMIx does the
  multiply-add in x's dtype; we do it in fp32 with one rounding.
- C3: `LinearProbe`: bit-identical (the same torch calls).

## D. Compile-time refusals (unit tests)

Each is refused with a message naming the item and, where xMIx's parser gives
one, its `file:line`:
- an op from step 4b (`SteeringVectorDotSubtractNormalized`), and a
  `.gates(...)` condition;
- a `SteeringVectorAdder` whose `scales` rows differ (names the first row
  that differs);
- a free name that the preamble does not define and no `--define` supplies;
- `biggerThan` with 2-class weights, or a condition on 2 layers;
- a preamble that raises (the error has the `.xmix` line number);
- a server launched in fp16 with an apps file compiled for bfloat16 (a real
  startup refusal, one server).

## E. Determinism and cache keys (unit tests)

- E1: compiling the same file twice gives byte-identical `apps.json` and
  tensor files, so the cache keys match across compiles.
- E2: changing a coefficient in the `.xmix` changes that app's cache key and
  no other app's.

## F. Front end against xMIx's parser (CPU)

xMIx's `parser.py` (loaded from its path, with stub `vllm` packages so
nothing of vLLM is imported) and ours parse the same inputs: the 7 files in
`xmix_examples/` and 8 broken variants (unknown op, unknown submodule,
literal argument, missing `.layers`, missing `.submodule`, bad slice,
unknown compare, `.layer("all")` in a condition).

- F1: for each example, the two IRs are equal field by field, apart from the
  ported struct types.
- F2: for each broken variant, both raise with the same message and location.

## Not in this step

xMIx's other ops and condition kinds (step 4b). Per-request values for
scales or coefficients. xMIx's `codegen`/`apply` source splicing, which slots
replace.
