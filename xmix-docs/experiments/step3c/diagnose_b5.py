"""Not a pre-registered check: the gate values around B5's failed requests."""

import json
import os

import torch

from check_b import OUT, load_hf, prompt_ids, reference, threshold

FAILED = (("default", 12, 34), ("chunked_mixed", 13, 48))  # (run, prompt, first bad token)


def main():
    ids, t = prompt_ids(), threshold()
    _tok, model = load_hf()
    res = []
    for run, k, bad in FAILED:
        raw = json.load(open(f"{OUT}/raw_{run}.json"))
        g1, g2 = ([x for x in raw if x["prompt"] == k and x["group"] == g][0] for g in (1, 2))
        _v, _gate, p = reference(model, ids[k] + g1["gen"][:-1], gate="own", t=t)
        sg = torch.tensor(g2["meta"]["xmix_read:probe_a"])[1, :, 0]
        near = ((p - t).abs() < 0.01).nonzero().flatten().tolist()
        res.append({"run": run, "prompt": k, "first_bad_token": bad, "near_threshold_tokens": near,
                    "reference": [float(p[i]) for i in near], "sglang_g2": [float(sg[i]) for i in near],
                    "g1_tokens_equal_g2": g1["gen"] == g2["gen"]})
    json.dump({"threshold": t, "requests": res}, open(os.path.join(OUT, "diagnose_b5.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
