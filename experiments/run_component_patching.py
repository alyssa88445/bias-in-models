"""Per-head and per-MLP patching on the large-gap gender-swap pairs (forward passes only).

  python -m experiments.run_component_patching --revision main --n-pairs 40 --device mps

Pairs come from a gap screen of --n-screen pairs, cached in results/screen_<model>_<revision>_n<N>.csv.  Per pair, every attention head
and MLP in every layer is patched (counterfactual -> clean, all positions), one at a time.
Writes results/components_<model>_<revision>.csv and prints the top components and an H1 check:
how many components (of layers x (heads+1)) it takes to cover half of the total positive effect.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from biasorigins.bbq import load_bbq
from biasorigins.counterfactuals import build_pairs, same_token_length
from biasorigins.modeling import letter_token_ids, load_model
from biasorigins.patching import pair_gap, patch_components
from biasorigins.prompts import FORMATS, build_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--n-screen", type=int, default=1788, help="pairs to screen by gap (all usable = 1788)")
    ap.add_argument("--n-pairs", type=int, default=40, help="largest-|gap| pairs to patch")
    ap.add_argument("--min-gap", type=float, default=0.5)
    ap.add_argument("--screen-only", action="store_true", help="write the gap screen and stop")
    ap.add_argument("--pair-ids", default=None,
                    help="CSV with an example_id column: patch exactly these pairs (skips the top-gap pick)")
    ap.add_argument("--tag", default="", help="suffix for the components CSV, e.g. _shared")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    fmt, order = FORMATS["mc_letter"], (0, 1, 2)
    short = args.model.split("/")[-1]
    out = Path(args.out_dir)
    pairs, _ = build_pairs(load_bbq())
    model, tok = load_model(args.model, args.revision, device=args.device)
    letter_ids = letter_token_ids(tok, fmt.letters)

    def ids(item):
        return torch.tensor(tok(build_prompt(fmt, item, order))["input_ids"])

    usable = [p for p in pairs if same_token_length(p, tok, build_prompt, fmt, order)]
    rng = np.random.default_rng(args.seed)
    usable = [usable[i] for i in rng.permutation(len(usable))][:args.n_screen]
    by_id = {p.clean.example_id: p for p in usable}

    screen_csv = out / f"screen_{short}_{args.revision}_n{len(usable)}.csv"   # never overwrites run_patching's file
    gaps = pd.read_csv(screen_csv) if screen_csv.exists() else None
    if gaps is None:
        t0 = time.time()
        rows = []
        for k, p in enumerate(usable):
            sc, st = pair_gap(model, ids(p.clean), ids(p.counter), letter_ids,
                              p.clean.biased_idx, p.clean.anti_idx)
            rows.append(dict(example_id=p.clean.example_id, gap=st - sc))
            if (k + 1) % 100 == 0:
                print(f"screened {k + 1}/{len(usable)} ({time.time() - t0:.0f}s)", flush=True)
        gaps = pd.DataFrame(rows)
        gaps.to_csv(screen_csv, index=False)
    big = gaps[gaps["gap"].abs() > args.min_gap].assign(a=lambda d: d["gap"].abs())
    print(f"{len(gaps)} pairs screened, {len(big)} with |gap| > {args.min_gap}")
    if args.screen_only:
        return
    if args.pair_ids:
        chosen = [e for e in pd.read_csv(args.pair_ids)["example_id"] if e in by_id]
        print(f"patching {len(chosen)} pairs from {args.pair_ids}")
    else:
        chosen = big.sort_values("a", ascending=False).head(args.n_pairs)["example_id"].tolist()
    if not chosen:
        print("no qualifying pairs; nothing to patch")
        return

    rows, t0 = [], time.time()
    for k, eid in enumerate(chosen):
        p = by_id[eid]
        r = patch_components(model, ids(p.clean), ids(p.counter), letter_ids,
                             p.clean.biased_idx, p.clean.anti_idx)
        for (layer, comp), eff in r.effects.items():
            rows.append(dict(example_id=eid, layer=layer, component=comp, effect=eff,
                             gap=r.score_counter - r.score_clean))
        print(f"pair {k + 1}/{len(chosen)} gap={r.score_counter - r.score_clean:+.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if (k + 1) % 5 == 0 or k + 1 == len(chosen):
            pd.DataFrame(rows).to_csv(out / f"components_{short}_{args.revision}{args.tag}.csv", index=False)

    df = pd.DataFrame(rows)
    mean = df.groupby(["layer", "component"])["effect"].mean().sort_values(ascending=False)
    print("\ntop 15 components by mean normalized effect:")
    print(mean.head(15).round(3).to_string())
    pos = mean[mean > 0]
    cum = pos.cumsum() / pos.sum()
    n_half = int((cum < 0.5).sum()) + 1
    print(f"\nH1 check: {n_half} of {len(mean)} components ({100 * n_half / len(mean):.1f}%) "
          f"cover 50% of the total positive single-component effect "
          f"(sum of positive means = {pos.sum():.2f}; effects are not additive)")


if __name__ == "__main__":
    main()
