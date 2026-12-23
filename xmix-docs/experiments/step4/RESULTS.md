# Step 4 checks: results

Run on 2026-12-23 against `PLAN.md`: committed before any run, and amended
once before any run to keep xMIx's three DSL submodules. Qwen2.5-0.5B
Instruct, fp16, CUDA graphs on. B's two runs went side by side on GPUs 0
and 1; C and the D server case ran on GPU 1.

| Check | Result |
|---|---|
| B1 read shapes | pass, both runs |
| B2 served values vs PyTorch | pass, both runs |
| B3 gate (compiled `biggerThan`) | pass: on for 44.3% of tokens; 0 disagreements outside the 0.01 margin (15 inside) |
| B4 each write is visible | **fail as written**: g3 moved `p4` by 0.0195, limit 0.02 (g1 0.045, g2 0.163) |
| C1 `SteeringVectorAdder` vs xMIx's | **fail as written**: 1-2 vectors bit-identical; 3-4 vectors max 2 ulp, predicted 1 |
| C2 `SteeringVectorScaledAdder` vs xMIx's | pass, bit-identical in all 18 cases (predicted up to 2 ulp) |
| C3 `LinearProbe` vs xMIx's | pass, bit-identical |
| D compile-time refusals (unit tests) and the dtype refusal (server) | pass |
| E determinism and cache keys (unit tests) | pass |
| F1 / F2 our parser vs xMIx's | pass: 7 examples give equal IR; 8 broken files give the same error and location |

## B. Served values against PyTorch

The four programs, compiled together, served to 96 requests in one batch.
Mean / max |SGLang - reference| (limits 0.005 / 0.05). The reference is
written from xMIx's class definitions and the check's own tensors, not from
the compiler's output:

| group : app | default run | chunked + mixed run |
|---|---|---|
| g0 : `p4` | 0.0008 / 0.035 | 0.0008 / 0.027 |
| g1 : `p1.cond` | 0.0008 / 0.007 | 0.0009 / 0.008 |
| g1 : `p4` (gated `SteeringVector`) | 0.0008 / 0.026 | 0.0008 / 0.029 |
| g2 : `p4` (`SteeringVectorAdder`, 2 of 3 vectors) | 0.0008 / 0.018 | 0.0008 / 0.036 |
| g3 : `p4` (`SteeringVectorScaledAdder`, `norm.pre_mlp`) | 0.0009 / 0.030 | 0.0008 / 0.022 |

**B4, fail as written.** B4 asked that each write move `p4` by at least 0.02
in mean, from its first layer on, so that B2 tests something. g3's write
(`1.5 v1` with `|v1| = 1` after the layer-5 to 12 norms) moved it by 0.0195
in both runs. That is 22 times g3's mean error against the steered
reference (0.0009), so B2 still told the steered result apart from the
unsteered one. But it is below the line I set, and I had not estimated
the size of a write at `norm.pre_mlp`. g1 (0.045) and g2 (0.163) clear it.

## C. Lowering against xMIx's own classes

xMIx's `write_activations.py` and `read_activations.py` were loaded from
their path, unchanged. Each case compiles a one-statement program and runs
the compiled app's hook beside xMIx's object built from the same tensors.

| op | cases | bit-identical | worst |
|---|---|---|---|
| `SteeringVectorAdder`, 1-2 vectors | 12 | 12 | 0 ulp |
| `SteeringVectorAdder`, 3-4 vectors | 12 | 10 | 2 ulp (5 elements over 0) |
| `SteeringVectorScaledAdder` | 18 | 18 | 0 ulp |
| `LinearProbe` | 12 | 12 | 0 ulp |

**C1, fail as written.** The prediction was at most 1 ulp with 3-4 vectors.
Of the 5 differing elements (`diagnose_c1.py`, not pre-registered), four
are 1 ulp off and one is 2 ulp: the result -1.42e-5, below fp16's smallest
normal number. Its neighbours there are 6e-8 apart, so 2 ulp is an absolute
difference of 1.2e-7. In every case ours and xMIx's are about equally far
from the fp64 answer; sometimes ours is on it, sometimes xMIx's is. The cause
is as predicted: the order of the fp32 sum of the vectors (xMIx reduces in
Triton per row; we sum once at compile time). The prediction overlooked fp16's
subnormal range, where one ulp is not relative to the value.

**C2 was better than predicted.** xMIx's `SteeringVectorScaledAdder` writes
`x + coeff * r` in fp16, and I expected double rounding. The results match
ours bit for bit, which is what one fused multiply-add with a single rounding
would give; I did not check the generated code to confirm that Triton fuses it.
Our side rounds `coeff` to `r`'s dtype first, as xMIx stores it.

## D. Refusals

Unit tests (`test_compile.py`), each with the message it must contain:

| program | message |
|---|---|
| `SteeringVectorDotSubtractNormalized` | `... is not supported yet (planned for step 4b)` |
| `.cond(self.c.gates(...))` with `CondProjCosSim` | same |
| `scales` with row 5 changed | `scales row 5 differs from row 0` |
| `SteeringVector(nope)` | `'nope' is not defined; define it in the preamble or with --define` |
| `biggerThan` with 2-class weights | `biggerThan needs a 1-class probe` |
| condition on layers `[1, 2]` | `a condition reads one layer` |
| preamble line 2 divides by zero | `a.xmix:2:1: preamble raised ZeroDivisionError` |

Server: `p3` compiled with `--dtype bfloat16`, served in fp16, stops at
startup with `... was compiled for bfloat16, but the model runs in float16;
compile it again with --dtype`.

## E. Determinism and cache keys

Compiling the same program twice gives byte-identical `apps.json` and tensor
files, and the same cache tags. Changing one statement's coefficient changes
that app's cache tag and not the other statement's.

## F. Front end

Our port and xMIx's parser (loaded from its path behind stub `vllm`
packages) give field-for-field equal IR for all 7 files in `xmix_examples/`,
and the same message and location for unknown op, unknown submodule, literal
argument, missing `.layers`, missing `.submodule`, a reversed slice, an
unknown compare, and `.layer("all")` in a condition.

## Unit tests and lint

- New `test/registered/unit/xmix/test_compile.py` (it needs its own fixture,
  temporary `.xmix` files): 2 tests, 7 refusal subtests, pass.
- `test_request_apps.py` (11), the add-vector kernel test (6), the
  server-argument docs table and API parity: pass.
- Changed files pass ruff 0.15.1 and isort 7.0.0. The ported files are ASCII
  only.
