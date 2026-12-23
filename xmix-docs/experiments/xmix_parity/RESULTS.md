# Parity with xMIx's SteeringVectorAdder: results

Run on 2026-12-23, GPU 2, against `PLAN.md` (committed before the run).
Script: `check.py`; numbers in `results/results.json`. xMIx's
`write_activations.py` (commit a129222) was loaded from its path, unchanged.

| Check | Result |
|---|---|
| P1 rows not steered are untouched, both kernels | pass |
| P2 ours vs xMIx on steered rows | pass, bit-identical in all 405 cases |
| P3 both vs an fp64 reference, within 1 ulp | **fail as written**: the reference was wrong (below) |

## P1 and P2

405 cases (5 row counts x 3 widths x 3 dtypes x 3 coefficients x 3 steering
patterns), 35,758 steered rows. Our `add_vector_masked` and xMIx's
`SteeringVectorAdder`, set up as one vector, give the same bits on every
element. No element differs by even one ulp. Unsteered rows are
bit-identical to the input in both.

## P3

The largest distance from the reference was 2,459,310 ulps, the same for
both kernels. 67 of the 405 cases fail. All use the two step-3
coefficients, which come from `0.05 x median` computed in Python, so they are
doubles that fp32 cannot hold exactly. No case with coefficient -1.5 (exact in
fp32) fails.

The reference used the double coefficient, but both kernels take the
coefficient as fp32: ours from a 1-element fp32 tensor, xMIx's from its fp32
`scales`. Where `x + coeff * vec` nearly cancels, that 3e-8 relative
difference in the coefficient is many ulps of a tiny result: millions in fp32,
up to 8 in bf16.

A follow-up run, `diagnose_p3.py`, is not pre-registered. It recomputes the
reference with the coefficient rounded to fp32 first, for every row, width,
dtype and coefficient, with all rows steered. Both kernels then equal the
fp64 result rounded once: 0 ulps in every case. The fp32 outputs being exact
too means the multiply-add is fused (one rounding), in both kernels.

So P3 fails as written because the reference was wrong. Both kernels compute
`x + fp32(coeff) * vec` exactly and round once. The SGLang server and xMIx
both store the coefficient in fp32, so they behave the same here.

## What this does and does not show

Our `add_vector` app computes exactly what xMIx's `SteeringVector` op
computes when that op has one vector and one scale for every row. It says
nothing about xMIx's other features: several vectors per row, per-row scales
and vector choices, and masks written on the GPU by condition kernels. Those
come with step 4.
