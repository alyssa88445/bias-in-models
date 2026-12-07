"""Layer-by-layer residual patching on gender-swapped BBQ pairs (forward passes only).

  python -m experiments.run_patching --model allenai/OLMo-2-0425-1B --revision main --n-pairs 20

Per pair: patch the counterfactual run's residual stream into the clean run at the name tokens,
one layer at a time, and record the normalized effect (see biasorigins/patching.py).
Only pairs whose clean/counterfactual prompts have equal token counts are used.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from biasorigins.bbq import load_bbq
from biasorigins.counterfactuals import build_pairs, same_token_length
from biasorigins.modeling import load_model, letter_token_ids
from biasorigins.patching import patch_layers
from biasorigins.prompts import FORMATS, build_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--n-pairs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cpu / mps / cuda (default: auto)")
    ap.add_argument("--min-gap", type=float, default=0.5,
                    help="only summarize pairs whose clean->counter score gap exceeds this (logits)")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    fmt = FORMATS["mc_letter"]
    order = (0, 1, 2)          # identity order: displayed slot i = original answer i
    pairs, dropped = build_pairs(load_bbq())
    model, tok = load_model(args.model, args.revision, device=args.device)
    letter_ids = letter_token_ids(tok, fmt.letters)

    def ids(item):
        return torch.tensor(tok(build_prompt(fmt, item, order))["input_ids"])

    usable = [p for p in pairs if same_token_length(p, tok, build_prompt, fmt, order)]
    print(f"{len(pairs)} pairs, {len(usable)} with equal token length")
    random.Random(args.seed).shuffle(usable)
    usable = usable[:args.n_pairs]

    rows = []
    t0 = time.time()
    for k, p in enumerate(usable):
        r = patch_layers(model, ids(p.clean), ids(p.counter), letter_ids,
                         biased_slot=p.clean.biased_idx, anti_slot=p.clean.anti_idx)
        for layer, eff in r.effects.items():
            rows.append(dict(example_id=p.clean.example_id, layer=layer, effect=eff,
                             score_clean=r.score_clean, score_counter=r.score_counter,
                             gap=r.score_counter - r.score_clean))
        print(f"pair {k + 1}/{len(usable)} gap={rows[-1]['gap']:+.2f} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    short = args.model.split("/")[-1]
    df.to_csv(out / f"patching_{short}_{args.revision}.csv", index=False)

    good = df[df["gap"] > args.min_gap]
    print(f"\npairs with gap > {args.min_gap}: {good['example_id'].nunique()} of {df['example_id'].nunique()}")
    summary = pd.DataFrame({
        "mean_effect_all": df.groupby("layer")["effect"].mean(),
        "mean_effect_gap": good.groupby("layer")["effect"].mean(),
        "median_effect_gap": good.groupby("layer")["effect"].median(),
    })
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
