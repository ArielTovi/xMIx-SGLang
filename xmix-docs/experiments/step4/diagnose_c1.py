"""Not a pre-registered check: where check C1's elements over 1 ulp are."""

import itertools
import json
import os

import torch

from check_c import DEV, DTYPES, HIDDEN, MAX_TOKENS, OUT, ROWS, compiled, load_xmix, ours_add, ulps


def main():
    xw = load_xmix()
    gen = torch.Generator().manual_seed(4)  # check_c's draws, in check_c's order
    found = []
    for rows, dtype, n in itertools.product(ROWS, DTYPES, (1, 2, 3, 4)):
        lib = torch.randn(4, HIDDEN, generator=gen).to(dtype)
        scales = torch.randn(4, generator=gen).to(dtype)
        idx = torch.randperm(4, generator=gen).to(torch.int32)
        x = torch.randn(rows, HIDDEN, generator=gen).to(DEV, dtype)
        app = compiled("self.a = SteeringVectorAdder(r=lib, scales=s, vec_indices=i, n_vecs_per_token=n)\n"
                       'm.write(self.a.run).layer([0]).submodule("mlp.post")\n',
                       {"lib": lib, "s": scales.repeat(MAX_TOKENS, 1), "i": idx.repeat(MAX_TOKENS, 1),
                        "n": torch.full((MAX_TOKENS,), n, dtype=torch.int32)}, dtype)
        obj = xw.SteeringVectorAdder(lib.to(DEV), scales.repeat(MAX_TOKENS, 1).to(DEV),
                                     idx.repeat(MAX_TOKENS, 1).to(DEV),
                                     torch.full((MAX_TOKENS,), n, dtype=torch.int32, device=DEV))
        obj.input_map.data.fill_(1)
        theirs = obj(x.clone(), torch.tensor([rows], dtype=torch.int32, device=DEV))
        ours = ours_add(app, x)
        d = ulps(ours, theirs)
        exact = x.double() + sum(scales[v].double() * lib[idx[v]].double() for v in range(n)).to(DEV)
        for r, c in (d >= 1).nonzero().tolist():
            found.append({"rows": rows, "dtype": str(dtype), "n": n, "ulp": int(d[r, c]),
                          "ours": float(ours[r, c]), "xmix": float(theirs[r, c]),
                          "exact_fp64": float(exact[r, c]),
                          "abs_diff": abs(float(ours[r, c]) - float(theirs[r, c]))})
    json.dump(found, open(os.path.join(OUT, "diagnose_c1.json"), "w"), indent=1)
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
