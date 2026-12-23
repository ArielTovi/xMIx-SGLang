"""Diagnostic for B4 (not a verdict): were the few decode EOL rows really gated?

For each g4 request with an EOL token among its decode inputs, compare SGLang's
q5 reads at that row, layers 16-23 (after q4's first write), against the
reference that gates every EOL row and one that gates only the prompt's.
"""

import json
import os

import torch

import common4b
from common4b import EOL, RESULTS, load_hf, prompt_ids, reference, tensors

# check_b.py's; importing it by name would find another step's check_b.
OUT = os.path.join(RESULTS, "check_b")


def main():
    ids = prompt_ids()
    _tok, model = load_hf()
    t = tensors()
    res = {}
    for run in ("default", "chunked_mixed"):
        rows = []
        for r in json.load(open(f"{OUT}/raw_{run}.json")):
            if r["group"] != 4:
                continue
            prompt, gen = ids[r["prompt"]], r["gen"]
            tokens = prompt + gen[:-1]
            decode_eol = [len(prompt) + j for j, i in enumerate(gen[:-1]) if i in EOL]
            if not decode_eol:
                continue
            got = torch.tensor(r["meta"]["xmix_read:q5"], device="cuda").float()
            full = reference(model, t, tokens, writes=["q4"])["q5"]
            # Same reference with only the prompt's EOL rows gated.
            eol_rows = torch.tensor([i in EOL and k < len(prompt) for k, i in enumerate(tokens)],
                                    device="cuda")
            with common4b.reference_hooks(model, t, writes=["q4"], eol_rows=eol_rows) as rec:
                model(torch.tensor([tokens], device="cuda"))
            prefill_only = torch.stack([rec["q5"][i] for i in sorted(rec["q5"])])
            for row in decode_eol:
                rows.append({
                    "row": row,
                    "vs_all_eol_gated": float((got[16:, row] - full[16:, row]).abs().mean()),
                    "vs_prompt_eol_only": float((got[16:, row] - prefill_only[16:, row]).abs().mean()),
                })
        res[run] = {"rows": rows,
                    "closer_to_all_gated": sum(x["vs_all_eol_gated"] < x["vs_prompt_eol_only"]
                                               for x in rows)}
        print(run, res[run]["closer_to_all_gated"], "of", len(rows))
    json.dump(res, open(os.path.join(OUT, "diagnose_b4.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
