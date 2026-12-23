# Step 4b checks: plan and expected results

Written and committed **before** any step-4b code or check runs. Results are
compared only against the expectations below.

Setup as in steps 1 to 4: `Qwen/Qwen2.5-0.5B-Instruct`, served in fp16,
`~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on. For 2026-12-23 only,
GPUs 0 and 1 may also be used, so B's two runs go side by side.

## What step 4b adds

xMIx's four remaining classes, so every op and condition in its `SPEC`
compiles. Read from `~/xMIx` (commit a129222):

| xMIx class | what it does per row `x` | xMIx's gate |
|---|---|---|
| `SteeringVectorDotSubtractNormalized(r, vec_indices)` | `u = r / r.norm()` in r's dtype; `d = sum(x * u)` in fp32; `x - d.to(x.dtype) * u` in x's dtype | `vec_indices[row] != 0` |
| `SteeringLinear(W, b, vec_indices)` | `x <- (x @ W.T + b)`, cuBLAS in W's dtype | `vec_indices[row] != 0`, and only rows listed in `token_indices[:n_valid]` |
| `CondProjCosSim(P, threshold)` (condition) | `y = tanh(x.float() @ P.T)`; `c = dot(x, y) / (norm(x) norm(y) + 1e-8)` in fp32; writes `c > threshold` into the steerer's gate buffer | - |
| `EOLTokenDetector(eol_token_ids)` (condition, model scope) | once per forward, before layer 0: `1` where the row's input token id is in the set | - |

### New apps (JSON) and kernels

- `project_out` (write): `vector` (saved in the serving dtype). The server
  computes `u = vector / vector.norm()` once at startup on the GPU in that
  dtype, the same torch call xMIx makes every forward. Kernel
  `interp.project_out_masked`: one program per row; the dot is summed in fp32
  over 1024-wide blocks, then `x - d.to(x.dtype) * u` as xMIx writes it.
- `linear` (write): `weight` `[hidden, hidden]`, `bias` `[hidden]`, both in the
  serving dtype. `torch.mm(x, weight.T, out=buf)`, `buf += bias` into a
  preallocated `[max_tokens, hidden]` buffer, then kernel
  `interp.copy_rows_masked` copies the selected rows into `x`. The GEMM runs on
  every row, as in xMIx.
- `cos_sim` (read): `projector` `[hidden, hidden]`, kept in fp32. Copies `x`
  into a preallocated fp32 buffer (xMIx's `x.float()` allocates), GEMM, `tanh_`,
  then kernel `interp.cos_sim_rows` with xMIx's formula and block size. It is a
  read app like `linear_probe`: `[layer][token][1]`, the cosine in fp32.
- Every write (`add_vector`, `project_out`, `linear`) takes either step 3c's
  `cond` or the new `token_cond: {token_ids}` (a saved 1-D int tensor), not
  both. A `cond` may now name a `cos_sim` app as well as a `linear_probe`.
- `token_cond` is staged with the token mask: before each forward, outside
  any graph, `values[:n] = 1.0` where `0 <= input_ids[r] <= max(token_ids)`
  and the id is in the set, else `0.0`; rows past `n` are zero. The write
  gates on `values > 0.5`, through step 3c's fused gate. This is xMIx's
  model-scope site (once per forward, before the layers) and adds no slot.
- The shared row test (mask bit, then gate) moves into one Triton helper
  that `add_vector_masked` also uses.
- Cache keys hash every file a write depends on, its condition source's
  files included (projector, token ids). Token conditions are a pure function
  of the token at that position, so prefix caching stays correct for them, as
  for 3c's probe conditions.

### Lowering

| xMIx statement | apps |
|---|---|
| `m.write(x.run)`, `x = SteeringVectorDotSubtractNormalized(steering_vector=r, vec_indices=vi, ...)` | `project_out`, vector `r` |
| `m.write(x.run)`, `x = SteeringLinear(W=W, b=b, vec_indices=vi)` | `linear` |
| `.cond(c.gates(B).layer([L]).submodule(S))`, `c = CondProjCosSim(P, t)` | hidden `cos_sim` app `<name>.cond` (projector `P`, at S, layer L) and `cond` (class 0, `bigger_than`, `t`) |
| `.cond(d.gates(B).layer("model"))`, `d = EOLTokenDetector(eol_token_ids=ids)` | `token_cond`, token ids `ids` |

Compile rules:
- `vi` (DotSubtract, Linear) must repeat one row (step 4's rule). Without a
  condition it must be all non-zero: all zero is refused ("never writes").
  With a gates condition its values are ignored, since xMIx overwrites them
  every forward.
- `B` must be the steerer's gate buffer: `input_map` for
  `SteeringVectorAdder` and `SteeringVector`, `vec_indices` for DotSubtract
  and Linear. Any other buffer, a `SteeringVectorScaledAdder` (it has no gate
  buffer) and non-default `via=`/`kind=` are refused.
- A `CondProjCosSim` condition reads one layer, as `biggerThan` does.
- A zero `steering_vector` is refused (xMIx divides by its norm: NaN).
- `W` and `P` must be `[hidden, hidden]`, `b` `[hidden]`.
- The preamble may write `from vllm.utils.look_for_eol_func import
  EOL_TENSOR` (as app2 does): the compiler resolves that one module to a copy
  of xMIx's two id lists. `--define self.NAME=VALUE` sets an attribute of
  `self`, for names such as app2's `self.combined_tensor`.

### Deliberate differences from xMIx

- `SteeringLinear`: nothing in xMIx ever writes `token_indices` or
  `n_valid_buf` (they stay zero), so it never writes a row. Ours writes the
  rows of the requests that name it, which is what the statement says (as
  step 4 did for the unconditional `SteeringVectorAdder`).
- A `biggerThan` condition on a DotSubtract or Linear write: xMIx's bridge
  fills `input_map`, which those classes never read, so the condition does
  nothing. Ours gates the write.
- Ordering: xMIx requires the condition's layers to be strictly before the
  write's. Ours keeps step 3c's rule (same layer and slot is fine, reads run
  first), so a few more programs compile.
- A `projector` given in fp16 or bf16 is widened to fp32 (exact); xMIx's
  `torch.mm` would raise on it.

## Programs

Tensors as in step 4 (`v0`, `v1`, `v2` norm 1, `lib = [v0, v1, v2]`, fp16),
plus, made by the check: `P = randn(896, 896, seed 50) / sqrt(896)` in fp32;
`W = 0.9 I + 0.05 randn(896, 896, seed 51) / sqrt(896)` and `b = 0.5 v2`,
fp16. `t_c` is the median of the unsteered reference's `cos_sim` at layer 12
`mlp.post` over all prompt tokens, fixed at build time.

- `q1.xmix`, app1's form: `SteeringVectorDotSubtractNormalized(steering_vector
  = 4 v1, vec_indices = full((2048,), 1))`, `.layer("all").submodule("mlp.post")`.
- `q2.xmix`, app3's form: DotSubtract with `steering_vector = v2` at
  `.layer[15:22].submodule("mlp.post")`, `.cond(CondProjCosSim(P, t_c)
  .gates("vec_indices").layer([12]).submodule("mlp.post"))`.
- `q3.xmix`, app6's form: `SteeringLinear(W, b, vec_indices = full 1)` at
  `.layer([13]).submodule("mlp.post")`.
- `q4.xmix`, app2's form: step 4's `p2` adder (`2 v2 - 3 v0`) at
  `.layer[15:22].submodule("mlp.post")`, `.cond(EOLTokenDetector(
  eol_token_ids=EOL_TENSOR, vocab_size=self.vocab_size).gates("input_map")
  .layer("model"))`, importing `EOL_TENSOR` as app2 does.
- `q5.xmix`: step 4's `p4` (probe_b `LinearProbe` read), `.layer("all")
  .submodule("mlp.post")`.

All five compile together: apps `q1`, `q2`, `q2.cond`, `q3`, `q4`, `q5`.

## A. Kernel tests (unit, GPU)

New files under `test/registered/kernels/ops/interp/`, against torch
references written from xMIx's formulas, fp16/bf16/fp32, rows 1/7/128, row
stride larger than hidden:
- `project_out_masked`, `copy_rows_masked`: matches the reference; rows whose
  mask bit is off or whose gate fails are bit-identical to the input; NaN
  gate never passes.
- `cos_sim_rows`: matches the reference within 1e-6.
- The existing `add_vector_masked` tests still pass after the helper move.

## B. Served values against PyTorch

Prompts: step 3's 24, each followed by `"\n\nAnswer in two short paragraphs."`
(one EOL token in each prefill). Each prompt goes once per group, all 144
requests in one batch; greedy, 48 tokens, `ignore_eos`:

| group | `xmix_apps` |
|---|---|
| g0 | `["q5"]` |
| g1 | `["q1", "q5"]` |
| g2 | `["q2", "q2.cond", "q5"]` |
| g3 | `["q3", "q5"]` |
| g4 | `["q4", "q5"]` |
| g5 | `["q1", "q3", "q4", "q5"]` |

Reference: the HF model on the GPU, teacher-forced on SGLang's tokens, with
hooks written from xMIx's class definitions and the check's own tensors (not
the compiler's output), applied at `mlp.post` in file order. DotSubtract:
`u = r / r.norm()` (fp16), `x - (x.float() @ u.float()).half()[:, None] * u`.
Linear: `x @ W.T + b` in fp16. Adder: as step 4. Gates: g2 uses SGLang's own
`q2.cond` decision per row (as 3c and 4 did), g4 and g5 compute the EOL gate
from the token ids. Reads: `sigmoid(x.float() @ W.T + b)`; cos as xMIx's
formula in fp32.

Pass if, in both runs:
- B1: `q5` is `[24][prompt_len + 47][1]` and `q2.cond` is
  `[1][prompt_len + 47][1]`.
- B2: per group, mean |SGLang - reference| of `q5` (and of `q2.cond` in g2) is
  at most 0.005, max at most 0.05.
- B3: g2's gate (`q2.cond > t_c`) is on for 20% to 80% of tokens and agrees
  with the reference's own decision except within 0.005 of `t_c`.
- B4: the EOL gate fires on exactly the rows whose token id is in the set:
  24 prefill rows in g4 (one per prompt), and at least 10 decode rows over
  g4. Counts reported for g5 too.
- B5 (each write is visible): for g1 to g5, on the `q5` layers from the
  write's first layer on, mean |SGLang - unsteered reference| is at least 3x
  mean |SGLang - steered reference|. (Replaces step 4's absolute 0.02, which
  was a guess.)

Run 1 is the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`.

## C. Kernels against xMIx's own classes (GPU, no server)

xMIx's `write_activations.py` and `cond_kernels.py` loaded from their paths,
unchanged, as in step 4's C. Rows 1, 7, 128; fp16 and bf16; hidden 896
unless noted.

- C1: `project_out` vs `SteeringVectorDotSubtractNormalized`, all rows on and
  a mixed on/off pattern (xMIx: `vec_indices`; ours: the mask bit):
  bit-identical. Off rows unchanged in both.
- C1b: same at hidden 4096, where xMIx's dot is split over 4 blocks and
  summed with atomics (order not fixed): at most 2 ulp of x's dtype; count
  reported.
- C2: `linear` vs `SteeringLinear`, with the check setting xMIx's
  `token_indices = arange(rows)` and `n_valid_buf = rows` (which xMIx itself
  never does), all on and mixed: bit-identical.
- C3: `cos_sim` values vs `CondProjCosSim.forward_backup`: bit-identical; the
  gate (`> t`) vs `CondProjCosSim.forward`'s `out_bool`: identical.
- C4: the staged token gate vs `EOLTokenDetector` on 128 ids mixing EOL ids,
  other ids, negative ids and ids at or past the vocabulary: identical.
- C5 (chained, as xMIx wires them): `CondProjCosSim` with
  `set_output_buffers(out_bool=[steer.vec_indices])` then DotSubtract, vs our
  `cos_sim` hook then gated `project_out`: bit-identical. `EOLTokenDetector`
  into a 2-vector `SteeringVectorAdder.input_map` vs our gated `add_vector`:
  bit-identical.

## D. Refusals (unit tests)

Each refused with a message naming the item (and the `.xmix` location where
the parser gives one):
- DotSubtract or Linear with `vec_indices` rows that differ, or all zero and
  no condition;
- a zero `steering_vector`; `W` or `P` not `[hidden, hidden]`;
- `.gates("input_map")` on a DotSubtract (names `vec_indices`); a gates
  condition on a `SteeringVectorScaledAdder`; `via=` given;
- a `CondProjCosSim` condition on 2 layers;
- apps JSON: `cond` and `token_cond` both set; `cond` naming an `add_vector`
  app; `token_ids` not a 1-D integer tensor (at server start).

## E. Cache keys (unit tests)

- E1: changing `P` changes `q2`'s key; changing the token ids changes `q4`'s;
  no other key changes.
- E2: compiling twice gives byte-identical output (step 4's E1, now with the
  new ops).

## F. xMIx's own examples

- F1: all 7 files in `xmix_examples/` compile (with `--define` for the names
  they leave free: `self.combined_tensor`, `self.vec_indices`, `arg1`,
  `cond_arg1`, `cond_arg2`, `_cond_bias`), to the apps the lowering table
  gives. app7 (layers 11 to 30) is refused by the server, not the compiler,
  since the model has 24 layers.
- F2: step 4's F1/F2 parser checks still pass.

## G. Cost (report only, no pass/fail)

Torch profiler, step 1's one-request workload, GPU 2 alone, one server with
q1 to q5: the decode replay's added kernels per app, and the decode step time
with no app named vs with `["q1", "q3", "q4"]` named. Expected: the `linear`
and `cos_sim` GEMMs run whether or not a request names them (as `linear_probe`
does); `project_out` launches one kernel per layer that returns early for
rows that are off.

## Not in this step

Models other than Qwen2; xMIx's MoE router steering (`moe_router_steering.py`,
not in its SPEC); skipping the `linear`/`cos_sim` GEMMs when no request names
them (goes to future-improvements).
