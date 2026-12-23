"""Post-hoc look at check.py's P3 failures; not a pre-registered check."""

import itertools
import json
import os

import torch

from check import COEFFS, DTYPES, HIDDEN, ROWS, load_xmix, ulps, xmix_adder

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    dev = torch.device("cuda")
    xw = load_xmix()
    gen = torch.Generator().manual_seed(0)
    out = {"coeff_is_fp32": {c: float(torch.tensor(c, dtype=torch.float32)) == c for c in COEFFS}}
    worst = {"ulp_vs_ref_fp32_coeff": 0}
    for rows, hidden, dtype, coeff in itertools.product(ROWS, HIDDEN, DTYPES, COEFFS):
        x = torch.randn(rows, hidden, generator=gen).to(dev, dtype)
        vec = torch.randn(hidden, generator=gen).to(dev)
        steer = torch.ones(rows, dtype=torch.bool, device=dev)
        theirs = xmix_adder(xw, vec, coeff, steer, dev)(
            x.clone(), torch.tensor([rows], dtype=torch.int32, device=dev))
        c32 = float(torch.tensor(coeff, dtype=torch.float32))
        exact = x.double() + c32 * vec.double()
        worst["ulp_vs_ref_fp32_coeff"] = max(
            worst["ulp_vs_ref_fp32_coeff"], int(ulps(theirs, exact.to(dtype)).max()))
    out.update(worst)
    print(json.dumps(out, indent=1))
    with open(os.path.join(HERE, "results", "diagnose_p3.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
