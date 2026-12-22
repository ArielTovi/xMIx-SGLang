# Step 2 checks: plan and expected results

Written and committed **before** running any step-2 check. Results are
compared only against the expectations below; a wrong setting gets a new run
with its own plan, never a retune of this one.

Setup as in step 1 (`../step1/PLAN.md`): GPU 2, `Qwen/Qwen2.5-0.5B-Instruct`,
fp16, `~/sglang-volta-compat/serve-volta.sh`, CUDA graphs on.

## What step 2 adds

A request names the apps it wants: `"xmix_apps": ["name", ...]` on
`/generate`. A request without the field runs no app. The scheduler turns the
names into bits (bit i = the i-th app in the `--xmix-apps` file) and each
forward builds a per-token int64 mask. Before every forward, the model copies
that mask into one fixed buffer that every hook kernel reads. Rows past the
batch, including CUDA-graph padding, are zero. An app that writes (every app
today) adds `xmix=<name>:<hash>` to the request's prefix-cache key. The hash
covers the app's spec and vector file.

Launch file for B to E: two apps on all 24 layers at `mlp.post`:
- `rand_all`: the step-1 check-B vector and coefficient (bit 0);
- `rand_all_b`: a second random unit vector (seed 2), same coefficient
  (bit 1).

## A. Unit tests

- The kernel test from step 1 still passes (it covers the mask bit).
- The existing request, scheduler and server-argument unit tests pass, or
  fail the same way without the step-2 changes.

## B. Mixed batches against PyTorch

The 16 check-B prompts of step 1, sent as **one** batch, in four groups of
four, interleaved (prompt i is in group i mod 4):

| group | `xmix_apps` | PyTorch reference |
|---|---|---|
| g0 | none (field absent) | no hook |
| g1 | `["rand_all"]` | `rand_all` hook |
| g2 | `["rand_all_b"]` | `rand_all_b` hook |
| g3 | `["rand_all", "rand_all_b"]` | both hooks, `rand_all` first |

Greedy, 48 tokens, `ignore_eos`. For each group, D = mean and max of
`|logprob SGLang - logprob PyTorch|` over its generated tokens (teacher
forcing, as in step 1). The noise floor is step 1's
`N = 0.0027 mean, 0.021 max`.

Pass if, run twice:
- B1, every group matches its own reference: mean D <= 2 N.mean + 0.01
  (0.0154) and max D <= 2 N.max + 0.05 (0.092).
- B2, no leakage: g0's mean D against the plain reference is inside B1. A
  leak of `rand_all` into g0 would show as a mean near 0.74, step 1's
  steered-vs-plain distance.
- B3: at least 2 of the 4 prompts in each group give PyTorch's greedy text
  for all 48 tokens (step 1: 14 of 16 overall).

Run 1 uses the default launch. Run 2 adds `--chunked-prefill-size 16
--enable-mixed-chunk`, so prompts are prefilled in chunks of 16 tokens and
the chunks share forwards with other requests' decode steps (MIXED mode).
Both runs must pass.

## C. Prefix cache

One prompt with a long shared start (a 300-token system message), 32 greedy
tokens. Sent one at a time, in this order, on a fresh server right after
`/flush_cache` (the health check's warm-up request is then gone):

| # | `xmix_apps` | expected `cached_tokens` | expected output |
|---|---|---|---|
| 1 | none | 0 | baseline text T0 |
| 2 | `["rand_all"]` | 0: no reuse of #1's KV | T1 |
| 3 | none | >= 300 | T0 |
| 4 | `["rand_all"]` | >= 300: reuse of #2's KV | T1 |
| 5 | `["rand_all_b"]` | 0 | T2, different from T1 |
| 6 | `["rand_all_b", "rand_all"]` | 0 | T3 |
| 7 | `["rand_all", "rand_all_b"]` | >= 300 (order does not matter) | T3 |

Pass if every row holds. In addition, T1 must equal the text of the same
request sent to a freshly started server: the first request there, so nothing
is cached. This shows the cache-hit path gives the same result as the
cold path.

## D. Requests the server must refuse

- D1: `xmix_apps: ["nope"]` gets HTTP 400 naming the unknown app and the
  installed ones; the server keeps serving.
- D2: `xmix_apps: ["rand_all"]` sent to a server launched without
  `--xmix-apps` gets HTTP 400.
- D3: a server launched with `--xmix-apps` plus a feature this does not
  support, e.g. `--tp 2`, would refuse to start. Not run: the user asked for
  one GPU only. The check is a code read of `install._check_supported`.

## E. Cost

Torch profiler, one request, 64 tokens, the step-1 check-C workload.

- E1: with two all-layer apps installed, every decode replay has
  804 + 48 = 852 kernels, whether or not the request uses an app.
- E2: decode-step time with both apps installed and the request naming
  none is within 3% of a server without apps (step 1 measured 5.35 ms).
  The 48 kernels exit at their first mask load.
- E3: decode-step time with the request naming `rand_all` is within 3% of
  step 1's all-layer app run (5.45 ms) plus E2's overhead.
- E4: the per-forward mask copy adds no kernels inside the graph; outside
  it, at most 2 kernels per forward when some request uses an app, and none
  in steady decode when no request does.

## F. Refusal rates in one mixed batch

The 500 evaluation prompts of step 1's check D, with step 1's direction
`r` and random control `u`, installed as three apps on layer 14:
`add` (+r), `sub` (-r), `rand` (+u). All five conditions go in **one**
`/generate` call:

| condition | prompts | `xmix_apps` |
|---|---|---|
| base | 100 harmful | none |
| base | 100 harmless | none |
| add | 100 harmless | `["add"]` |
| sub | 100 harmful | `["sub"]` |
| rand | 100 harmless | `["rand"]` |

Same scorer, greedy, 64 tokens.

Pass if:
- F1: each condition's refusal rate is within 3 points of step 1's SGLang
  rate (93, 5, 86, 24, 5).
- F2: per prompt, the refusal label agrees with step 1's SGLang label on at
  least 95% of prompts in each condition.
- F3: step 1's E0 to E3 still hold on these rates.

Step 1 ran each condition on its own server, so this checks that apps
running side by side in one batch give each request what it asked for.
