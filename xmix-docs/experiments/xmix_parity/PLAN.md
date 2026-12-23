# Parity with xMIx's SteeringVectorAdder: plan and expected results

Written and committed **before** running the check. Results are compared only
against the expectations below.

## Question

Our `add_vector` app runs `add_vector_masked` (`sglang.kernels.ops.interp`).
Steps 1 to 3 compared it with a PyTorch hook we wrote. This check compares it
with xMIx's own code: `SteeringVectorAdder` in
`~/xMIx/vllm/activations_extractor/write_activations.py` (xMIx commit
a129222), the class xMIx's `.xmix` op `SteeringVector` builds.

## Setup

- xMIx's file is loaded from its path, unchanged. vLLM is not installed in our
  venv, so a stand-in `vllm.triton_utils` module gives it `triton` and `tl`,
  which is all that module re-exports for this file. Nothing under `~/xMIx` is
  written.
- GPU 2, the `sglang-volta` venv, so both kernels build with the same Triton.
- xMIx configured as one steering vector: `r = vec[None]` (fp32),
  `scales[:, 0] = coeff` for every row, `vec_indices = 0`,
  `n_vecs_per_token = 1`, `input_map` = 1 on the steered rows, and
  `n_valid = rows`. `max_tokens` = 512.
- Ours: `add_vector_masked(x, vec, coeff, mask, bit=5)` with fp32 `vec`, as
  `AddVector` stores it, and bit 5 set in `mask` on the same rows.
- Grid: rows 1, 7, 64, 300, 512; hidden 896 (Qwen2.5-0.5B), 1000 (not a
  multiple of xMIx's 512 block), 4096; x in fp16, bf16, fp32; coeff 0.161,
  2.087, -1.5 (the first two are step 3's coefficients); steered rows: all,
  none, and a random half (seeded).

## Pass criteria

- P1: rows that are not steered are bit-identical to the input in both
  outputs.
- P2: steered rows are bit-identical between xMIx and ours. Both add in fp32
  and round once, so we expect no difference. If some elements differ by
  exactly one unit in the last place of the output dtype and no element
  differs by more, that is reported as a pass with the count: it can only
  come from one compiler fusing the multiply-add into an FMA and the other
  not.
- P3: both match the fp64 reference `x + coeff * vec`, rounded once to the
  output dtype, to within one unit in the last place.

Any element more than one unit in the last place apart is a fail.

## Not in this check

xMIx's other features: several vectors per row, per-row scales and vector
choices, and masks written on the GPU by a condition kernel. Those belong to
step 4, where `AddVector` grows into the full `SteeringVectorAdder`
behaviour.
