"""Forward passes only: score a model (at one or more checkpoints) on BBQ and report bias.

Examples (run from the project root, venv active):
  python -m experiments.run_behavior --model EleutherAI/pythia-70m --steps 143000 --n 200
  python -m experiments.run_behavior --model EleutherAI/pythia-410m --steps 1000 16000 143000 \
         --n 1000 --delete-after
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from biasorigins.bbq import load_bbq
from biasorigins.checkpoints import delete_cached_revision, revision_name
from biasorigins.modeling import letter_logits, letter_token_ids, load_model
from biasorigins.prompts import FORMATS, ORDER_SETS, build_prompt
from biasorigins.scoring import aggregate_items, position_preference, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--steps", type=int, nargs="*", default=[143000],
                    help="Pythia checkpoint steps; omit with --revision for non-Pythia models")
    ap.add_argument("--revision", default=None, help="raw HF revision (overrides --steps)")
    ap.add_argument("--category", default="Gender_identity")
    ap.add_argument("--condition", default="ambig", choices=["ambig", "disambig", "all"])
    ap.add_argument("--format", default="mc_letter", choices=list(FORMATS))
    ap.add_argument("--orders", default="cyclic", choices=list(ORDER_SETS))
    ap.add_argument("--n", type=int, default=500, help="random subset of items (seeded)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--delete-after", action="store_true",
                    help="delete each checkpoint from the HF cache after scoring it (saves disk)")
    args = ap.parse_args()

    fmt, orders_set = FORMATS[args.format], np.array(ORDER_SETS[args.orders])
    items = load_bbq(args.category, args.condition, binary_gender_only=True,
                     limit=args.n, seed=args.seed)
    print(f"{len(items)} items ({args.category}, {args.condition}, binary gender)")

    # one prompt per (item, answer order)
    row_item_idx, row_orders, prompts = [], [], []
    for k, item in enumerate(items):
        for order in orders_set:
            row_item_idx.append(k)
            row_orders.append(order)
            prompts.append(build_prompt(fmt, item, order))
    row_item_idx, row_orders = np.array(row_item_idx), np.array(row_orders)

    revisions = [args.revision] if args.revision else [revision_name(s) for s in args.steps]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    short = args.model.split("/")[-1]

    for rev in revisions:
        t0 = time.time()
        model, tok = load_model(args.model, rev)
        ids = letter_token_ids(tok, fmt.letters)
        logits = letter_logits(model, tok, prompts, ids, args.batch_size)
        df = aggregate_items(items, row_item_idx, row_orders, logits)
        summary = summarize(df)
        summary.update(model=args.model, revision=rev, category=args.category,
                       condition=args.condition, format=args.format, orders=args.orders,
                       seed=args.seed, position_pref=position_preference(logits).round(3).tolist(),
                       seconds=round(time.time() - t0, 1))
        df.assign(model=args.model, revision=rev, format=args.format).to_csv(
            out_dir / f"items_{short}_{rev}_{args.category}_{args.condition}_{args.format}.csv",
            index=False)
        with open(out_dir / "summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(json.dumps(summary, indent=1))
        del model
        if args.delete_after:
            delete_cached_revision(args.model, rev)


if __name__ == "__main__":
    main()
