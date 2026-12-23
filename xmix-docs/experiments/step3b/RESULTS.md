# Step 3b checks: results

Run on 2026-12-23, GPU 2, against `PLAN.md` (committed before any step-3b
run). Scripts: `check_b.py` (B, C1), `check_c.py` (C2, C3), `check_d.py`,
`check_e.py`, with the apps from `common3b.py`; numbers in `results/`.
Traces and server logs stay local (`results/.gitignore`).

| Check | Result |
|---|---|
| B1 to B4, read values vs PyTorch, both runs | pass |
| C1 each request gets only the apps it named | pass |
| C2 prefix cache | pass |
| C3 streaming refused with HTTP 400 | **fail as written**: refused, but inside an HTTP 200 stream (below) |
| D1 to D3 kernels and cost | pass; D2 close to its limit |
| E1, E2 startup refusals | pass |
| Unit tests and lint | pass |

## B. Values against PyTorch, in mixed batches

24 prompts in one batch, 6 per group, 16 generated tokens. Mean / max
|SGLang - PyTorch| over every value of every request in the group (limits
0.005 / 0.05), and the spread of the reference values (B4, at least 0.1):

| group : app | default run | chunked + mixed run | reference std |
|---|---|---|---|
| g1 : `probe_a` | 0.0013 / 0.016 | 0.0013 / 0.025 | 0.30 |
| g2 : `probe_b` | 0.0009 / 0.026 | 0.0008 / 0.030 | 0.33 |
| g3 : `probe_a` (with `steer_attn`) | 0.0015 / 0.013 | 0.0017 / 0.019 | 0.20 |
| g3 : `probe_b` (with `steer_attn`) | 0.0008 / 0.022 | 0.0007 / 0.016 | 0.35 |

- B1: every reading request returned exactly `[layers][prompt_len +
  15][classes]`. Pass.
- B2: every mean is at most 0.0017, about a third of its limit, and every
  max at most 0.030, three fifths of its limit. Pass.
- B3: g3's `probe_a` is 0.025 (both runs) from a reference that reads after
  the write, against at least 0.02. Pass, with less margin than I expected:
  the plan's estimate of the write's effect on the probe was about 0.1.
  Measured against its own error (0.0015), the gap is 16 times.
- B4: the reference values spread with a standard deviation of 0.20 to
  0.35, so the probes were not saturated. Pass.
- The chunked run's log shows 132 of 138 prefill batches scheduled beside
  running decodes, so read rows came from mixed batches.

## C. Routing, cache and refusals

- C1: in both B runs, plain requests had no `xmix_read:` key, and each
  reading request had exactly the keys of the apps it named. Pass.
- C2: a 433-token prompt, one request at a time. Pass.

  | request | cached_tokens |
  |---|---|
  | 1. no apps (after flush) | 0 |
  | 2. `probe_b` | 0 (skips the lookup) |
  | 3. no apps | 432 |
  | 4a. flush, `probe_b` | 0 |
  | 4b. no apps | 432 |

  Request 2's values equal the cold run 4a exactly (max difference 0.0).
  Row 4b shows a read request still inserts its KV.
- C3: `steer_attn` with `stream: true` got 200 and streamed, as expected.
  `probe_b` with `stream: true` was refused, but with HTTP status 200: the
  body is one SSE error event, `"xMIx read apps ['probe_b'] do not support
  streaming yet."` with `"code": 400`, then `[DONE]`, and no tokens.
  SGLang has already sent the stream's 200 status when it validates the
  request; every streamed validation error arrives this way. So C3 fails as
  written. The request is still refused and generates nothing.

## D. Cost

Step 1's one-request workload. One server without apps, then one with the
three apps; on the second, a request without apps and a request using
`probe_b`.

| | no-app server | apps, unused | `probe_b` used |
|---|---|---|---|
| kernels per decode replay (63 replays) | 804 | 936 | 936 |
| decode replay (median) | 5361 us | 5883 us | 5878 us |
| replay start to next replay start (median) | 8550 us | 10876 us | 9550 us |

- D1: every replay has 936 kernels. Aligning the replay with the 2026-12-20
  baseline leaves it intact, with only insertions: 24 add-vector kernels and
  108 probe kernels, 4 per probe layer (`dot_kernel`, `reduce_1Block_kernel`,
  a half-precision add, the sigmoid). At the 3 layers where `probe_a` and
  `steer_attn` share `attention.post`, the probe's 4 kernels come before the
  add, so reads run first in the graph too. Pass.
- D2: +522 us, a ratio of 1.097 (limit 1.10). Pass, close to the limit. The
  plan expected about 300 us (6%): a probe layer costs about 17 us, not 9.
  Ways to skip unused probes are in section 2 of
  `xmix-docs/future-improvements.md`.
- D3: using `probe_b` adds, per decode step, exactly one
  `indexSelectSmallIndex` kernel, one pinned host-to-device copy (the row
  index) and one device-to-host copy (the values), and leaves the replay
  unchanged (ratio 0.999). On the replay-to-replay period, the measure I had
  in mind for D3, the ratio is 0.88. Pass. That period is mostly CPU time
  and varies by more than the effect: the unused run's was longer than the
  used one's. So it cannot resolve 5% either way, but the added GPU work is
  the three small operations above.

Not a check: the median count of eager kernels between replays was 13 on
the no-app server and 17 on the apps server, the same for unused and used.
Step 3 saw the reverse (17 and 13), so it varies between server starts.

## E. Startup refusals

- E1: weights with 128 columns stopped the server during the prefill graph
  capture: `RuntimeError: mat1 and mat2 shapes cannot be multiplied
  (4096x896 and 128x2)`. Pass.
- E2: a 3-entry bias for 2 classes stopped the server at install: `app
  'bad_E2': bias has 3 entries for 2 classes`. Pass.

## Unit tests and lint

- `test/registered/unit/xmix/test_request_apps.py`, 8 tests, pass. New
  (in the same file, per the admission rule):
  - read apps stay out of the mask and cache key, and refuse streaming;
  - each request gets only its own rows, at its token positions, across a
    chunked extend, a mixed batch and decode, and only when it asked;
  - a retracted request's values are replaced, not appended;
  - a batch without reads produces no output to copy;
  - reads run before writes in a slot, whatever the file order.
- Every other unit-test file that touches customized_info, the output
  streamer, the tokenizer's meta_info, prefix matching, the forward observer
  or xMIx, one file per process: 32 pass. Plus API parity, io_struct, the
  server-argument docs table and the add-vector kernel test: pass.
- My first version padded `None` for requests without a request-level
  value, which broke a test that pins `[]` there. The fix keeps `[]` and
  has the tokenizer skip empty `xmix_read:` values instead. Checks B and C
  were run again on the final code, with the same numbers. D and E ran
  before that fix, which touches neither graph kernels nor startup.
- Six `mem_cache` files fail the same way with step 3b stashed: the Volta
  `sgl_kernel` stand-in lacks a KV transfer kernel, and the HiCache hash
  extension cannot build here (no Ninja or OpenSSL headers).
- Changed files pass ruff 0.15.1 (the repo's selection and format) and
  isort 7.0.0.
