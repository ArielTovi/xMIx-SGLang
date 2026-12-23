# Step 3c checks: results

Run on 2026-12-23 against `PLAN.md` (committed before any run). Qwen2.5-0.5B
Instruct, fp16, CUDA graphs on. B's two runs went side by side on GPUs 0
and 1; C on GPU 2 while E ran on GPU 1; D alone on GPU 2 with the other GPUs
idle.

| Check | Result |
|---|---|
| A unit tests: kernel gate, cond refusals, cache tags, placement | pass |
| B1 shapes | pass, both runs |
| B2 the test is informative | pass: gate on for 44.6% of g2's tokens; on and off both in 24 of 24 requests |
| B3 gate decisions vs PyTorch | pass: 0 disagreements outside the 0.01 margin (13 tokens inside it) |
| B4 values (g2 forced, g0 never, g3 always) | pass, both runs |
| B5 gate works without naming the probe | pass, 23 of 24 per run; each failure is a flip at a token within 0.01 of `t` |
| B6 the gate does something | pass: 0.046 from *never*, 0.060 from *always* (limit 0.02) |
| C1-C5 prefix cache and streaming | pass |
| D1 kernels | pass as worded, **but the script's verdict was false** (below) |
| D2 cost of a gated write | pass: 0.999 x the unused replay time |
| E1-E4 startup refusals | pass |
| Parity with xMIx's kernel (rerun) | unchanged: bit-identical, same `results.json` |

`t` = 0.25705, the median of `probe_a` layer 14 class 0 over the 901 prompt
tokens (HF reference, no write).

## B. Values against PyTorch

96 requests in one batch (24 prompts x 4 groups), 16 tokens each. Mean / max
|SGLang - PyTorch| (limits 0.005 / 0.05):

| group : app | reference gate | default run | chunked + mixed run |
|---|---|---|---|
| g0 : `probe_b` | never | 0.0008 / 0.035 | 0.0008 / 0.027 |
| g2 : `probe_a` | forced (SGLang's) | 0.0011 / 0.009 | 0.0012 / 0.015 |
| g2 : `probe_b` | forced | 0.0008 / 0.022 | 0.0008 / 0.022 |
| g3 : `probe_b` | always | 0.0008 / 0.027 | 0.0008 / 0.030 |
| g1 : `probe_b` (B5) | own | 0.0008 / 0.177 | 0.0009 / 0.238 |

The g1 maxima come from one request per run. B5 allows such a request if a
reference gate value within 0.01 of `t` comes at or before its first token
that is off by more than 0.05 (`diagnose_b5.py`, not pre-registered):

- Default run, prompt 12, token 34 (a prompt token): the reference value
  **is** `t`, because `t` is the median of these very values and this token
  is the median. The strict `>` puts the reference off; SGLang's fp16 value
  0.25806 puts it on.
- Chunked run, prompt 13, token 48 (a generated position): reference 0.2554
  (off), SGLang 0.2581 (on).

Both are the expected effect of thresholding values that carry about 1e-3
of noise. Choosing `t` as the median of the same values guaranteed one token
exactly on the boundary; a threshold away from the data would avoid that.
B3's 13 near-threshold tokens are the same kind of boundary cases. Gate
decisions depend only on the tokens (writes at layers 15-23 cannot change
layer 14), so both runs had the same on fraction, 44.6%.

B6: g2's `probe_b` at layers 15-23 is far from both a reference that never
steers (mean 0.046) and one that always steers (0.060), while within 0.0008
of the forced-gate reference. So the per-row gate, not an all-or-nothing
write, produced the values.

## C. Prefix cache and streaming

One 433-token prompt, cache flushed first:

| request | cached_tokens | criterion |
|---|---|---|
| 1 `steer_if` | 0 | C1 |
| 2 `steer_if` again | 432 | C2: same 8 tokens, logprobs within 0.0034 (limit 0.05) |
| 3 `[]` | 0 | C3 |
| 4 `steer_always` | 0 | C4: the `cond` is in the key |
| 5 `steer_if`, `stream: true` | 432 | C5: HTTP 200, same text as 1 |

A conditional write does not skip the lookup, and its cache hit gives the
cold run's tokens.

## D. Cost

One server with `probe_a`, `probe_b` and `steer_if`, step 1's one-request
workload, 63 decode replays per profile.

- **D1.** Every replay in both profiles has 921 kernels, the predicted
  804 + 27 x 4 + 9. The script's verdict is false because its difflib
  alignment (reused from step 3b) matched a repeated layer pattern wrongly
  and reported one whole layer as inserted. The criterion as worded,
  "removing the probe and add kernels gives the baseline kernel for kernel",
  was then checked directly (`results/check_d/diagnose_d1.json`). With the
  27 four-kernel probe groups and the 9 adds removed, all 126 replays equal
  the 2026-12-20 baseline. The gate adds no kernel.
- **D2.** Replay wall time with `steer_if` used: 5,830 us vs 5,835 us unused
  (ratio 0.999, limit 1.05). The add kernel's median went from 2.4 us
  (masked off, early exit) to 2.8 us. The replay-to-replay period ratio,
  reported only, was 1.06 (8.83 ms to 9.35 ms). The period is set by the
  CPU-bound scheduler and was noisy in step 3b too (0.88 there).

## E. Startup refusals

| case | error line |
|---|---|
| E1 | `cond layer 13 is not one of 'probe_a''s layers [2, 14, 22]` |
| E2 | `cond cls 2, but 'probe_a' has 2 classes` |
| E3 | `its probe 'probe_a' at layer 14 attention.post must run before the write's first layer 10 attention.post` |
| E4 | `cond app 'steer_always' is not a linear_probe` |

## A. Unit tests and lint

- Kernel test file: 2 new cases. Gated rows match PyTorch for both compares,
  with a strided fp16 gate, NaN gates and a gate equal to the threshold
  (fails both strict compares). A threshold changed after capture is seen by
  the replay. 6 tests pass.
- `test_request_apps.py`, 3 new cases, 11 pass:
  - a conditional write's cache key changes with the `cond`, the threshold
    and the probe's weights;
  - a `cond` naming an unknown app, a non-probe app or a non-finite
    threshold is refused. msgspec refuses the last one itself while decoding
    (`Number out of range`), so a separate finite check would be dead code;
  - placement: the same slot or a later slot of the probe's layer is
    allowed; an earlier slot or layer is refused; the gate is the right
    column of the probe buffer.
- Also pass: the kernel registry and namespace tests (8 files), API parity.
- Changed files pass ruff 0.15.1 and isort 7.0.0.
