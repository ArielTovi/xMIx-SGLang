# Step 4b checks: results

Run on 2026-12-23 against `PLAN.md`, which was committed before any step-4b
code or check ran. Qwen2.5-0.5B-Instruct, fp16, CUDA graphs on. B's two runs
went side by side on GPUs 0 and 1. C, the kernel tests, the B scoring and the
app7 server case ran on GPU 2; G ran on GPU 0, alone on that GPU.

| Check | Result |
|---|---|
| A kernel tests | pass: 9 tests, 164 subtests (the new file and `add_vector_masked`'s) |
| B1 read shapes | pass, both runs |
| B2 served values vs PyTorch | pass, both runs |
| B3 `CondProjCosSim` gate | pass: on for 44.8% / 44.3% of tokens; 0 disagreements outside the 0.005 margin (293 / 291 inside) |
| B4 EOL gate rows | **fail as written**: 24 prefill rows as required, but 5 and 7 decode rows, not the required 10 or more |
| B5 each write is visible | pass: 4.6x to 51x (limit 3x) |
| C1-C5 kernels vs xMIx's classes | pass, all bit-identical (C1b at hidden 4096 too, where up to 2 ulp was allowed) |
| D refusals (unit tests) | pass |
| E cache keys and determinism (unit tests) | pass |
| F1 xMIx's 7 examples compile; app7 refused by the server | pass |
| F2 step 4's parser checks | pass |
| G cost | report only; see below |

## One change to the implementation, before any B result

PLAN.md says `linear` and `cos_sim` write their GEMM outputs into
preallocated `[max_tokens, hidden]` buffers. The first B launch failed at
startup with CUDA out of memory: `max_tokens` is the eager runner's ceiling
(the KV pool, about 2M rows here), so each fp32 `[max_tokens, 896]` buffer
was 6.8 GB. The hooks now allocate those outputs per call, sized by the
forward, as xMIx's own `x.float()` does; under CUDA graphs that memory comes
from the graph's pool. No criterion changed. C was run again after the
change and passed again, and the startup failure was before any request, so
no B value was seen before the change.

## B. Served values against PyTorch

Five programs compiled together (apps `q1`, `q2.cond`, `q2`, `q3`, `q4`,
`q5`), 144 requests in one batch, 48 tokens each. `t_c = 0.010936`. Mean / max
|SGLang - reference| (limits 0.005 / 0.05):

| group : app | default run | chunked + mixed run |
|---|---|---|
| g0 : `q5` | 0.0008 / 0.023 | 0.0008 / 0.029 |
| g1 : `q5` (DotSubtract, all layers) | 0.0008 / 0.031 | 0.0007 / 0.023 |
| g2 : `q2.cond` (cos score) | 0.0001 / 0.001 | 0.0001 / 0.0007 |
| g2 : `q5` (DotSubtract gated by `CondProjCosSim`) | 0.0008 / 0.022 | 0.0008 / 0.025 |
| g3 : `q5` (SteeringLinear, layer 13) | 0.0008 / 0.024 | 0.0008 / 0.024 |
| g4 : `q5` (adder gated by `EOLTokenDetector`) | 0.0008 / 0.022 | 0.0008 / 0.035 |
| g5 : `q5` (q1, q3 and q4 together) | 0.0008 / 0.029 | 0.0008 / 0.027 |

B5, mean |SGLang - unsteered reference| against mean |SGLang - steered
reference|, on the layers from each write's first: g1 0.037 vs 0.0008 (49x),
g2 0.0044 vs 0.0009 (4.7x), g3 0.016 vs 0.0009 (17x), g4 0.0055 vs 0.0010
(5.8x), g5 0.039 vs 0.0008 (51x). The chunked run gives the same within 0.3x.

**B4, fail as written.** B4 asked for at least 10 decode rows whose input
token is in xMIx's EOL set over g4's 24 requests, so that the gate would be
tested in decode as well as prefill. The model produced 5 (default run) and 7
(chunked run) such tokens in 48 tokens per request; the bound was a guess.
The prefill side is as required: 24 rows, one per prompt.

What the run does show (a diagnostic, not a change of verdict;
`diagnose_b4.py`, `results/check_b/diagnose_b4.json`): at each of those 12
decode rows, SGLang's `q5` reads on layers 16 to 23 match the reference that
gates every EOL row (mean difference 0.0004 to 0.0024) and not the reference
that gates only the prompt's (0.061 to 0.266). So the gate fired on every
decode EOL row there was. B2 passing for g4 and g5 also means it did not fire
on other rows, which would show as differences far above 0.05.

## C. Kernels against xMIx's own classes

xMIx's `write_activations.py` and `cond_kernels.py`, loaded unchanged.
Rows 1, 7 and 128; fp16 and bf16; our side built through the installer
(`_write_hook`, `_cos_sims`, `_token_gate`).

- C1: `project_out` vs `SteeringVectorDotSubtractNormalized`, all rows on and
  a mixed pattern: bit-identical in all 12 cases; off rows unchanged in both.
- C1b: the same at hidden 4096, where xMIx sums 4 block partials with
  atomics: bit-identical in all 12 (up to 2 ulp allowed).
- C2: `linear` vs `SteeringLinear` (with the check setting the
  `token_indices` and `n_valid_buf` that xMIx itself never sets):
  bit-identical in all 12.
- C3: `cos_sim` vs `CondProjCosSim`: values bit-identical, gate flags
  identical, in all 6 (the threshold is the median of each case's values).
- C4: the staged token gate vs `EOLTokenDetector` on 128 ids (32 EOL ids,
  negative ids, ids at and past the vocabulary): identical over all 2048 rows.
- C5: `CondProjCosSim` wired into DotSubtract's `vec_indices`, and
  `EOLTokenDetector` wired into a 2-vector adder's `input_map`, against our
  gated hooks: bit-identical in all 12 cases.

## D, E. Unit tests

`test_compile.py` (3 tests, 14 subtests) and `test_request_apps.py` (14
tests, 10 subtests) pass. They cover every D refusal in PLAN.md and E1/E2:
a new projector changes only the cos-gated write's key, new token ids change
only the EOL-gated write's key, and a recompile is byte-identical. The
`token_ids` refusal is tested on `XmixTokenMask.add_token_set`, the call the
server makes at startup.

## F. xMIx's examples

All 7 files in `xmix_examples/` compile to the apps of PLAN.md's lowering
table (`check_f.py`, `results/check_f.json`). app7 (layers 11 to 30)
compiles, and the server refuses it at startup: "app 'app7': no layers [24,
25, 26, 27, 28, 29, 30] in this model" (`check_f_app7.py`). Step 4's
`check_f.py` passes again (F2).

## G. Cost (report only)

One server with q1 to q5 installed, step 1's one-request workload:
- 948 kernels per decode replay, every replay; 804 baseline plus 144
  inserted, all insertions. Per layer: `q5` 4 kernels and `q1` 1 on every
  layer, `q2` and `q4` 1 each on layers 15 to 22, `q2.cond` 4 on layer 12
  (copy to fp32, GEMV, `tanh`, the score kernel), `q3` 4 on layer 13 (GEMV,
  split-K reduce, bias add, the row copy).
- Decode graph replay 6.04 ms with `["q1", "q3", "q4"]` named against
  6.01 ms with no app named (1.005x).
- Decode step period 9.99 ms against 8.95 ms (1.12x). Step 3c's mask staging
  alone gave 1.06x. The rest is the token-set staging, which runs outside the
  graph before each forward (the eager gap median went from 13 to 20
  kernels). `future-improvements.md` section 9 has the fix: run it inside
  the graph, as xMIx does.

## Files

`check_b.py` (build / serve / score), `check_c.py`, `check_f.py`,
`check_f_app7.py`, `check_g.py`, `diagnose_b4.py`, `common4b.py`;
results under `results/` (`*.pt`, raw outputs and logs are not committed;
`check_b.py build` rebuilds the tensors from their seeds).
