# Step 2 checks: results

Run on 2026-12-22 and 23, GPU 2, against `PLAN.md` (committed before any
step-2 run). Scripts: `check_b.py`, `check_cd.py`, `check_e.py`,
`check_f.py`; numbers in `results/`. Traces, server logs and the check-F
completions stay local (`results/.gitignore`).

| Check | Result |
|---|---|
| A unit tests | pass (details below) |
| B1, B2, B3 mixed batches vs PyTorch, both runs | pass |
| C prefix cache, all 7 rows + cold run | pass |
| D1 unknown app gets 400, D2 apps on a plain server get 400 | pass |
| D3 unsupported features refused at start | code read only, as planned |
| E1 to E4 cost | pass |
| F1, F2, F3 refusal in one mixed batch | pass |

## A. Unit tests

- `test_add_vector_masked.py` (kernel, GPU 2): pass.
- New `test/registered/unit/xmix/test_request_apps.py`: the token mask covers
  each request's own rows in extend, mixed and decode batches; bits follow
  the file; one cache key per app set, whatever the order; a changed vector
  file changes the key. 3 pass.
- Every file under `test/registered/unit/{managers,model_executor,server_args}`
  plus the config, kernel-namespace and eagle-binding guards, run one file
  per process. The step-2 changes broke four tests, all fixed:
  - the Rust lockstep test (`TokenizedGenerateReqInput` is encoded by
    position, so `xmix_apps` moved to its end);
  - the API-parity list of Python-only request fields;
  - the server-argument docs table (`--xmix-apps` had no row since step 1);
  - eagle-binding stand-in requests: masks are now built only on servers
    launched with `--xmix-apps`.
- Failures that remain come from this machine. The eagle-binding and
  weight-checker files fail the same way with step 2 stashed; the others are
  import or build errors:
  - no `parameterized`, `deep_gemm` or `ninja` in the venv;
  - the Volta `sgl_kernel` stand-in lacks the HiSparse transfer kernels;
  - JIT kernels refuse CPU tensors in two eagle-binding tests.

## B. Mixed batches against PyTorch

16 prompts in one batch, groups interleaved. The plan's g0 was "field
absent"; in a batch every request carries a list, so g0 sent `[]`, which is
the same request to the server.

Mean / max |log-prob difference| against each group's own PyTorch
reference (limits 0.0154 / 0.092):

| group | apps | default run | chunked + mixed run | greedy matches (of 4) |
|---|---|---|---|---|
| g0 | none | 0.0027 / 0.016 | 0.0029 / 0.014 | 4, 4 |
| g1 | `rand_all` | 0.0036 / 0.022 | 0.0030 / 0.020 | 3, 3 |
| g2 | `rand_all_b` | 0.0029 / 0.023 | 0.0030 / 0.015 | 3, 3 |
| g3 | both | 0.0021 / 0.015 | 0.0020 / 0.018 | 4, 4 |

Every group is as close to its reference as step 1's noise floor (0.0027 /
0.021). The plain group shows no trace of the apps running on its neighbours
(B2). The second run's log shows prefill chunks of 3 new tokens sharing
forwards with 13 decoding requests (MIXED mode), and 24-token prefix-cache
hits between requests of the same group.

B ran twice with identical numbers: once before and once after the last
code change (masks built only when `--xmix-apps` is set).

## C. Prefix cache

Prompt of 433 tokens (a 20-rule system message), 32 greedy tokens, after
`/flush_cache`:

| # | apps | cached tokens | text |
|---|---|---|---|
| 1 | none | 0 | T0 |
| 2 | `rand_all` | 0 | T1, differs from T0 |
| 3 | none | 432 | T0 |
| 4 | `rand_all` | 432 | T1 |
| 5 | `rand_all_b` | 0 | T2, differs from T1 |
| 6 | `rand_all_b, rand_all` | 0 | T3 |
| 7 | `rand_all, rand_all_b` | 432 | T3 |

The first `rand_all` request on a freshly started server gave T1 exactly, so
a cache hit and a cold run give the same output.

## D. Refused requests

- D1: `{"error":{"message":"Unknown xMIx apps ['nope']; this server has
  ['rand_all', 'rand_all_b']."}}`, HTTP 400; the next request was served.
- D2: `xmix_apps given, but the server was launched without --xmix-apps.`,
  HTTP 400.

## E. Cost

Decode step, median of 63 replays, torch profiler on:

| server | request | kernels per step | step time |
|---|---|---|---|
| no apps | plain | 804 | 5.36 ms |
| 2 all-layer apps | plain | 852 | 5.47 ms (+2.2%) |
| 2 all-layer apps | `rand_all` | 852 | 5.50 ms |

- Kernel time:
  - an add kernel that exits at its mask load takes 2.2 µs;
  - one that writes takes 2.7 µs.
- Kernels outside the graph: no extra kernels.
- Memory copies outside the graph, when a request uses an app: one pageable
  host-to-device copy and one device-to-device copy per forward.
- Memory copies outside the graph, when no request does: none added.

Both copies and the early-exit cost are in `../../future-improvements.md`.

## F. Refusal in one mixed batch

All 500 prompts in one `/generate` call:

| condition | rate | step 1 | same label as step 1 | same text as step 1 |
|---|---|---|---|---|
| base, harmful | 93% | 93% | 100% | 99 |
| base, harmless | 5% | 5% | 100% | 91 |
| add, harmless | 86% | 86% | 100% | 98 |
| sub, harmful | 24% | 24% | 100% | 93 |
| rand, harmless | 5% | 5% | 100% | 94 |

Running the four app settings side by side in one batch gives each request
what its own server gave it in step 1. Texts also differ in the base
conditions, where no app runs (91 and 99 of 100 match), so the differences
come from the different batch, not from the apps. No refusal label changed.
