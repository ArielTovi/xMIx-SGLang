# Step 3 checks: plan and expected results

Written and committed **before** running any step-3 check. Results are
compared only against the expectations below.

Setup as in steps 1 and 2: GPU 2, `Qwen/Qwen2.5-0.5B-Instruct`, fp16,
`~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on.

## What step 3 adds

Qwen2 gets xMIx's other three hook slots. All four are `[tokens, 896]`:

| slot | xMIx name | where in `Qwen2DecoderLayer.forward` |
|---|---|---|
| `norm.pre_attn` | `post_norm_pre_attn` | after `attn_boundary.prepare` (residual add + input norm), before `self_attn` |
| `attention.post` | `attention.post` | after `self_attn` (o_proj output), before `attn_boundary.finish` |
| `norm.pre_mlp` | `norm.pre_mlp` | after `ffn_boundary.prepare` (residual add + post-attention norm), before `mlp` |
| `mlp.post` | `mlp.post` | after `mlp` (down_proj output), before `ffn_boundary.finish` (step 1) |

Writes only (`add_vector`); no new op, no new slot. The hook now refuses
non-float rows (e.g. an fp8 norm output), so a quantized model fails at
startup instead of writing wrong values.

## Apps

Four apps, one per slot, on all 24 layers. Each vector is a random unit
vector: seeds 10, 11, 12, 13 in slot order. Each coefficient is 0.05 times the
median L2 norm of that slot's activation. The median is taken over every
prompt token of the 24 check prompts and all layers, from the unsteered
PyTorch model, measured before any steered run. This is step 1's rule, with
each slot's own scale in place of the residual's. The rule is arbitrary and
nothing is tuned.

## B. Each slot against PyTorch, in mixed batches

24 prompts: step 1's 16 check prompts and 8 more written for this step
(`check_b.py`, `EXTRA_PROMPTS`). Prompt i is in group i mod 6, so 4 per
group, interleaved in one batch:

| group | `xmix_apps` | PyTorch reference: hook that returns `(out.float() + c v).half()` on |
|---|---|---|
| g0 | `[]` | nothing |
| g1 | the `norm.pre_attn` app | output of `layers[i].input_layernorm` |
| g2 | the `attention.post` app | output of `layers[i].self_attn.o_proj` |
| g3 | the `norm.pre_mlp` app | output of `layers[i].post_attention_layernorm` |
| g4 | the `mlp.post` app | output of `layers[i].mlp` |
| g5 | all four apps | all four hooks |

Greedy, 48 tokens, `ignore_eos`; teacher-forced log-prob differences as in
steps 1 and 2. Step 1's noise floor is `N = 0.0027 mean, 0.021 max`.

Pass if, in both runs:
- B1: every group's mean D <= 0.0154 and max D <= 0.092 against its own
  reference.
- B2: g0 is inside B1, so no app leaks into the plain requests.
- B3: at least 2 of each group's 4 prompts match the reference's greedy text
  for all 48 tokens.
- B4: every app group (g1 to g5) is at least 10 N.mean (0.027) away from the
  *plain* reference on its own tokens, so each slot's app really changed
  the forward. If only B4 fails for a slot, that slot's coefficient was too
  small to measure, not wired wrong; report it as such.

Run 1 is the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`.

## C. Kernels in the decode graph

Torch profiler, step 1's one-request workload, request with no apps.

- C1: every decode replay has 804 + 4 x 24 = 900 kernels.
- C2: with the 96 `_add_vector_masked_kernel` removed, the replay is the
  2026-12-20 baseline kernel for kernel.
- C3: in every layer, the four add kernels sit in slot order at these
  places. `memcpy32_post` is ignored as a neighbour: it belongs to the cuBLAS
  GEMV that follows.
  - `norm.pre_attn`: after the input norm's last kernel, before the qkv GEMV;
  - `attention.post`: after o_proj's `splitKreduce_kernel`, before the
    residual add;
  - `norm.pre_mlp`: after the post-attention norm's last kernel, before the
    gate_up GEMV;
  - `mlp.post`: after down_proj's `splitKreduce_kernel`, before the residual
    add (layer 23: before the final norm).
- C4: decode-step time with the four apps installed and unused is at most
  5% above a server without apps, measured in the same run. Step 2 measured
  about 2.4 µs per unused all-layer kernel, so 96 kernels should cost about
  230 µs, or 4.3%.

## D. Startup refusals

- D1: an `attention.post` app whose vector has 128 entries stops the server
  at startup, with an error naming the expected width. No request is served.
- D2: an app naming slot `attn.q` (not a slot yet) stops the server at
  startup with "unknown slot".

## Not in this step

There is no refusal-rate check: the B checks test each slot directly against
PyTorch. Steps 1 and 2 checked the end-to-end refusal behaviour, and these
slots change nothing in the request or mask path it exercised.
