# Step 3 checks: results

Run on 2026-12-23, GPU 2, against `PLAN.md` (committed before any step-3
run). Scripts: `check_b.py`, `check_c.py`, `check_d.py`; numbers in
`results/`. Traces and server logs stay local (`results/.gitignore`).

| Check | Result |
|---|---|
| B1 to B4, each slot vs PyTorch in mixed batches, both runs | pass |
| C1 to C4, decode-graph kernels and idle cost | pass |
| D1, D2, startup refusals | pass |
| Unit tests and lint | pass |

## Apps

Median L2 norm of each slot's activation (unsteered PyTorch, 24 prompts,
all layers) and the coefficient that gives (0.05 x median):

| slot | median norm | coeff |
|---|---|---|
| `norm.pre_attn` | 41.73 | 2.087 |
| `attention.post` | 3.22 | 0.161 |
| `norm.pre_mlp` | 31.23 | 1.562 |
| `mlp.post` | 6.50 | 0.325 |

## B. Each slot against PyTorch, in mixed batches

24 prompts in one batch, 4 per group, interleaved. Mean / max |log-prob
difference| against each group's own PyTorch reference (limits 0.0154 /
0.092), the distance from the plain reference (B4, at least 0.027), and
greedy matches out of 4 (B3, at least 2):

| group | apps | default: mean / max | B4 | greedy | chunked + mixed: mean / max | B4 | greedy |
|---|---|---|---|---|---|---|---|
| g0 | none | 0.0028 / 0.036 | - | 4 | 0.0026 / 0.014 | - | 4 |
| g1 | `norm.pre_attn` | 0.0033 / 0.022 | 0.257 | 4 | 0.0032 / 0.024 | 0.256 | 4 |
| g2 | `attention.post` | 0.0026 / 0.021 | 0.111 | 3 | 0.0022 / 0.018 | 0.110 | 4 |
| g3 | `norm.pre_mlp` | 0.0024 / 0.018 | 0.057 | 4 | 0.0030 / 0.016 | 0.058 | 3 |
| g4 | `mlp.post` | 0.0034 / 0.021 | 0.219 | 4 | 0.0037 / 0.021 | 0.219 | 4 |
| g5 | all four | 0.0031 / 0.021 | 0.444 | 4 | 0.0027 / 0.019 | 0.444 | 3 |

- Every group's mean is at step 1's noise floor (0.0027). The g0 max in the
  default run, 0.036, is above step 1's noise max (0.021) but well inside
  B1; g0 is the plain request, so it reflects batch noise, not an app.
- Each slot's app moves its group 20 to 95 times the noise mean away from
  the plain model, and the all-slot group moves furthest.
- The chunked run's log shows prefill chunks scheduled beside running
  decodes (`#running-req: 1` with `--enable-mixed-chunk`), so mixed forwards
  ran.

## C. Kernels in the decode graph

Step 1's one-request workload, request with no apps; one server without
apps, then one with the four apps, same run.

| | no-app server | four apps, unused |
|---|---|---|
| kernels per decode replay (63 replays) | 804 | 900 |
| decode step (median) | 5357 us | 5604 us |
| graph memcpys | 0 | 0 |
| `_add_vector_masked_kernel` (median, early exit) | - | 2.11 us |

- C1: 900 = 804 + 96 in every replay. Pass.
- C2: without the 96 adds, the replay equals the 2026-12-20 baseline kernel
  for kernel. Pass.
- C3: the adds come in groups of four per layer, and each sits where the
  plan says: after the norm's last `float16_copy` and before the next GEMV
  (`norm.pre_attn`, `norm.pre_mlp`); after the o_proj / down_proj
  `splitKreduce_kernel` and before the residual add (`attention.post`,
  `mlp.post`; layer 23's `mlp.post` before the final norm). No add is
  misplaced. Pass.
- C4: +247 us, a ratio of 1.046 (limit 1.05). The plan predicted about
  230 us (4.3%) from step 2's 2.4 us per idle kernel. Pass, but with little
  margin: four idle all-layer apps cost almost 5% of a decode step on this
  0.5B model. Ways to skip idle apps are in section 2 of
  `xmix-docs/future-improvements.md`.

Not a check: the median number of eager kernels between replays was 17 on
the no-app server and 13 with apps. Step 1 counted 13 to 13.5 on both, so
this varies between server starts rather than with the apps.

## D. Startup refusals

- D1: an `attention.post` app with a 128-entry vector stopped the server
  before it served a request. The log ends in `ValueError: vec must be
  contiguous with shape (896,)`, raised when graph capture first runs the
  hook. Pass.
- D2: slot `attn.q` stopped the server at startup with `ValueError: app
  'bad_D2': unknown slot 'attn.q'`. Pass.

## Unit tests and lint

- GPU 2: `test_add_vector_masked.py` (4 tests, 72 subtests),
  `test_request_apps.py` (3), `test_kernels_namespace.py` (35),
  `test_qwen2_legacy_weight_loader.py` (2): all pass.
- Changed files pass ruff 0.15.1 (the repo's rule selection and format) and
  isort 7.0.0.
