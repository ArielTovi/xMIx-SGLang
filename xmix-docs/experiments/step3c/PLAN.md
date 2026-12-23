# Step 3c checks: plan and expected results

Written and committed **before** running any step-3c check. Results are
compared only against the expectations below.

Setup as in steps 1 to 3b: `Qwen/Qwen2.5-0.5B-Instruct`, fp16,
`~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on. For 2026-12-23 only,
GPUs 0 and 1 may also be used, so independent checks run side by side, one
server per GPU. D (timing) runs alone, on GPU 2, with nothing else on the
machine's GPUs.

## What step 3c adds

Conditions: a probe gating a write, as xMIx's
`.cond(LinearProbe.biggerThan(w, t).layer([18]).submodule("mlp.post"))`.

What xMIx does, from `write_activations.py` and `xmix/codegen.py`: the
condition is a per-token check, made in the same forward at an earlier layer.
Its 0/1 result per row goes into the steerer's `input_map`, and the steerer
adds only on rows where it is 1. The compare is strict (`val > t` for
`bigger`, `val < t` for `smaller`). It keeps no state across tokens, and the
codegen refuses a condition layer that is not before every steered layer.

Ours:

- An `add_vector` app takes an optional `cond`:
  `{"probe": <linear_probe app>, "layer": L, "cls": c, "compare":
  "bigger_than" | "smaller_than", "threshold": t}`.
- Row `r` gets the add when the request's mask bit is set **and**
  `probe[L][r][c] > t` (or `< t`). The probe value is the fp16 sigmoid in the
  probe's buffer, compared in fp32. NaN never passes.
- The compare is fused into the add kernel (`add_vector_masked` gains an
  optional gate row and threshold), so a condition adds no kernel launch.
- The probe runs on every row anyway (step 3b), so a request does not have to
  name the probe to use the conditional write. It gets the probe's values only
  if it names it.
- Order: the probe's (layer, slot) must come no later than the write's first
  (layer, slot). At the same slot, reads run before writes (step 3b), so the
  write sees this forward's probe value.
- **Prefix cache: no skip.** The condition is a function of the token's own
  activations at an earlier layer, so a cached prefix's KV is what a cold run
  computes. The cache tag of a conditional write also hashes the `cond` and
  the probe's spec, weights and bias, so changing any of them splits the
  cache. The P3 case (state that builds up over tokens) does not arise with
  xMIx's conditions.

Not in this step: xMIx's two other condition kinds. `EOLTokenDetector` gates
on token ids at model scope; `CondProjCosSim` gates `vec_indices`, which needs
step 4's vector library.

## Apps

| app | op | slot | layers | details |
|---|---|---|---|---|
| `steer_if` | add_vector | `attention.post` | 15 to 23 | step 3's vector, coeff 0.5 x 3.22 = 1.61; `cond`: `probe_a`, layer 14, class 0, `bigger_than`, `t` |
| `steer_always` | add_vector | `attention.post` | 15 to 23 | the same, without `cond` |
| `probe_a` | linear_probe | `attention.post` | 2, 14, 22 | step 3b's, 2 classes |
| `probe_b` | linear_probe | `mlp.post` | all 24 | step 3b's, 1 class |

`t` is the median of `probe_a` layer 14 class 0 over every prompt token of the
24 prompts, from the HF reference without any write, computed by the check
before any server starts. So the gate is on for about half the prompt tokens.
Steering at layers 15 to 23 cannot change layer 14, so the gate depends only
on the tokens.

The file lists `steer_if` first, before the probe it uses.

## A. Unit tests (CPU and one GPU)

- Kernel: with a gate, rows whose gate fails, whose mask bit is off, or whose
  gate is NaN are bit-identical; the others match PyTorch as in step 1. Both
  compares; a strided gate (a column of a `[rows, classes]` buffer); a
  threshold changed after capture is seen by the replay.
- Config: `cond` naming an unknown app, or an app that is not a
  `linear_probe`, is refused when the file loads. A non-finite threshold is
  refused.
- Cache tags: a conditional write's tag differs from the same write without
  `cond`, and changes with the threshold and with the probe's weights.

## B. Values against PyTorch, in mixed batches

Each of the 24 prompts (step 3's) is sent once per group, all 96 requests in
one batch, interleaved:

| group | `xmix_apps` |
|---|---|
| g0 | `["probe_b"]` |
| g1 | `["steer_if", "probe_b"]` |
| g2 | `["steer_if", "probe_a", "probe_b"]` |
| g3 | `["steer_always", "probe_b"]` |

Greedy, 16 tokens, `ignore_eos`. Reference: the HF model, teacher-forced on
each request's prompt plus its SGLang output tokens, with step 3b's read hooks
and a gated write hook on `o_proj` at layers 15 to 23:
`out.float() + coeff * v * gate[row]`, rounded to fp16 (an off row comes back
bit-identical). The gate is one of:
- *own*: the reference's `probe_a` layer 14 class 0 (fp32) `> t`;
- *forced*: SGLang's decision, `float(p) > t` on the fp16 value g2 returned;
- *always* / *never*.

Pass if, in both runs:
- B1: g2's `probe_a` and every group's `probe_b` have the step 3b shape,
  `[layers][prompt_len + 15][classes]`.
- B2 (the test is informative): over g2's tokens, SGLang's gate is on for 20%
  to 80% of them, and on and off both occur in at least 20 of the 24 requests.
  If B2 fails, B is reported as uninformative, not passed.
- B3: SGLang's gate decisions (g2) equal the reference's *own* decisions on
  every token, except tokens whose reference value is within 0.01 of `t`.
  The number of such tokens is reported.
- B4: values within step 3b's limits (mean |SGLang - reference| at most 0.005,
  max at most 0.05, per group and app):
  - g2 (`probe_a`, `probe_b`) against the *forced* reference;
  - g0 against *never*; g3 against *always*.
- B5 (the gate works without naming the probe): g1's `probe_b` against the
  *own* reference, per request, within B4's limits, for at least 22 of 24
  requests; any request that fails has a reference gate value within 0.01 of
  `t` at or before its first token that is off by more than 0.05.
- B6 (the gate is doing something): g2's `probe_b`, layers 15 to 23, is at
  least 0.02 (four times B4's mean) in mean distance from the *never*
  reference and from the *always* reference, both teacher-forced on g2's own
  tokens.

Run 1 is the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`, so prompts are split and gated rows come from mixed
batches. The two runs go on two GPUs at once.

## C. Prefix cache and streaming

One long shared prompt (step 3b's C prompt), cache flushed first, requests one
at a time, 8 greedy tokens, `ignore_eos`:
1. `["steer_if"]`: cached_tokens 0.
2. `["steer_if"]` again: cached_tokens at least 90% of the prompt (a
   conditional write does not skip the lookup), and the same 8 tokens as 1,
   with logprobs within 0.05.
3. `[]`: cached_tokens 0 (no sharing with `steer_if`).
4. `["steer_always"]`: cached_tokens 0 (the `cond` is in the key).
5. `["steer_if"]` with `stream: true`: HTTP 200 and the same 8 tokens as 1.

## D. Cost

Torch profiler, step 1's one-request workload, on GPU 2 alone. One server with
`probe_a`, `probe_b` and `steer_if`; the 2026-12-20 no-app baseline for the
kernel list.

- D1: decode replays have the same kernel count every time:
  804 + 27 probe layers x 4 + 9 adds = 921. Removing the probe and add kernels
  gives the baseline kernel for kernel. No other new kernel.
- D2: decode step time of a request using `steer_if` is at most 5% above the
  same server's time with no apps named. (Step 3b's read cost is already in
  both; the 9 gated adds cost about 2 us each.)

## E. Startup refusals

Each stops the server at startup with an error naming the item:
- E1: `cond.layer` 13, not one of `probe_a`'s layers (names 13 and
  `[2, 14, 22]`).
- E2: `cond.cls` 2 for a 2-class probe (names 2 and 2 classes).
- E3: a conditional write at layers 10 to 23 with `cond.layer` 14 (the probe
  runs after the write's first layer; names both).
- E4: `cond.probe` naming `steer_always` (not a `linear_probe`).

E runs on GPUs 0 and 1 while C runs on GPU 2.

## Not in this step

Token-id and cosine conditions; conditions that keep state across tokens
(design P3); gating vector choice (`vec_indices`), which is step 4.
