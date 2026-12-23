# Step 3b checks: plan and expected results

Written and committed **before** running any step-3b check. Results are
compared only against the expectations below.

Setup as in steps 1 to 3: GPU 2, `Qwen/Qwen2.5-0.5B-Instruct`, fp16,
`~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on.

## What step 3b adds

Read apps, and the delivery of their values to the requests that asked.

- **Op `linear_probe`**, xMIx's `LinearProbe`: `sigmoid(x @ W.T + b)` in the
  model dtype, as cuBLAS `mm`, then a bias add, then a sigmoid, into a fixed
  buffer per app (`[layers, max_tokens, classes]`). It runs on every row, like
  xMIx's. App fields: `weights` (a saved `(classes, hidden)` or `(hidden,)`
  tensor), `bias` (a saved `(classes,)` or scalar tensor), slot, layers. Any of
  the four step-3 slots. No new slot.
- **Order in a slot:** reads run before writes, whatever the file order.
- **Delivery:** after each forward that holds a reading request, the rows of
  the requests that read are gathered on the GPU and copied to the host with
  the batch result, through SGLang's forward-observer path. Each request keeps
  only its own rows and only the apps it named. When it finishes, the response
  has `meta_info["xmix_read:<app>"]`, shaped `[layer][token][class]`. Layers
  are the app's layers in ascending order. Tokens are every token the model
  ran for the request: the prompt, then each generated token except the last,
  so `prompt_len + completion_tokens - 1` of them.
- **Prefix cache:** a request with a read app skips the prefix lookup, so it
  computes every prompt token, but still inserts its KV. Read apps stay out of
  the cache key and out of the per-token mask (only writes need the mask).
- **Refused for now:** a read app with `stream: true` gets HTTP 400.

## Apps

From the vectors and medians of step 3 (`../step3/results/check_b/`):

| app | op | slot | layers | details |
|---|---|---|---|---|
| `probe_a` | linear_probe | `attention.post` | 2, 14, 22 | 2 classes |
| `probe_b` | linear_probe | `mlp.post` | all 24 | 1 class |
| `steer_attn` | add_vector | `attention.post` | all 24 | step 3's vector, coeff 0.25 x 3.22 = 0.805 |

Probe weights are `randn(classes, 896) * 2 / m`, with `m` the slot's median
activation norm from step 3 (3.22 for `attention.post`, 6.50 for
`mlp.post`), so logits have a standard deviation near 2 and the sigmoid is
not saturated. Biases are `0.5 * randn(classes)`. Seeds 20, 21 (weights) and
22, 23 (biases). The weights are saved in fp16, the model dtype.

The file lists `steer_attn` first. It shares `attention.post` with
`probe_a`, so B3 tests that the read still runs before the write.

## B. Values against PyTorch, in mixed batches

24 prompts (step 3's), prompt i in group i mod 4, interleaved in one batch:

| group | `xmix_apps` |
|---|---|
| g0 | `[]` |
| g1 | `["probe_a"]` |
| g2 | `["probe_b"]` |
| g3 | `["probe_a", "probe_b", "steer_attn"]` |

Greedy, 16 tokens, `ignore_eos`. Reference: the HF model, teacher-forced on
each request's prompt plus its SGLang output tokens, with PyTorch hooks: a read
hook on `self_attn.o_proj` (layers 2, 14, 22) and on `mlp` (all layers) that
records `sigmoid(out.float() @ W.float().T + b.float())`, and for g3 the
step-3-style write hook on `o_proj`, registered after the read hook.

Pass if, in both runs:
- B1: for every reading request and app, the shape is exactly
  `[layers][prompt_len + 15][classes]`.
- B2: per group and app, the mean |SGLang - reference| over all values is at
  most 0.005 and the max at most 0.05. (The probe runs in fp16 and its input
  differs from HF's by step 1's noise, about 1e-3 relative; 0.005 is 10 times
  the expected error.)
- B3: g3's `probe_a` read the value before the write: against a reference
  whose read hook runs after the write hook, its mean distance is at least
  0.02 (four times B2's mean limit).
- B4: the reference values are not flat: their standard deviation over all
  tokens is at least 0.1 for each app, so B2 tests something.

Run 1 is the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`, so prompts are split and read rows come from mixed
batches.

## C. Routing, cache and refusals

- C1 (in B's runs): g0 responses have no `xmix_read:` key; g1 only
  `xmix_read:probe_a`; g2 only `xmix_read:probe_b`; g3 both.
- C2, prefix cache, one long shared prompt, cache flushed first, requests one
  at a time:
  1. no apps: cached_tokens 0;
  2. `probe_b`: cached_tokens 0 (it skips the lookup), and its values equal
     a cold run of the same request (after a flush) within 1e-3;
  3. no apps: cached_tokens at least 90% of the prompt, so read requests do
     not split or block the cache;
  4. flush, then `probe_b`, then no apps: the no-app request still hits at
     least 90%, so the read request inserted its KV.
- C3: `probe_b` with `stream: true` gets 400; `steer_attn` alone with
  `stream: true` gets 200.

## D. Cost

Torch profiler, step 1's one-request workload; a server without apps and one
with the three apps, same run.

- D1: decode replays with apps installed have the same kernel count in every
  replay. Removing the probe and add kernels gives the 2026-12-20 baseline
  kernel for kernel. The count per probe layer is reported, not predicted.
- D2: decode step time with apps installed but unused is at most 10% above
  the no-app server. Expected cost: 27 probe layers x about 9 us (step 3's
  cuBLAS bench: 5 to 9 us per small GEMM, plus two small kernels) plus 24
  idle adds x 2.1 us, about 300 us, or 6%.
- D3: decode step time of a request using `probe_b` is at most 5% above the
  same server's unused time. The gather and copy are small (24 values per
  token).

## E. Startup refusals

- E1: a `linear_probe` whose weights have 128 columns stops the server at
  startup with an error naming 896.
- E2: a `linear_probe` whose bias has 3 entries for 2 classes stops the
  server at startup with an error naming both counts.

## Not in this step

Conditions (a probe gating a write) are step 3c. Streaming read values, and
keeping read values beside the radix tree so a cache hit can still return
them, are later.
