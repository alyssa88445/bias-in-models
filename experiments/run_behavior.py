"""Forward passes only: score a model (at one or more checkpoints) on BBQ and report bias.

Examples (run from the project root, venv active):
  python -m experiments.run_behavior --model EleutherAI/pythia-70m --steps 143000 --n 200
  python -m experiments.run_behavior --model EleutherAI/pythia-410m --steps 1000 16000 143000 \
         --n 1000 --delete-after
  # OLMo-2 1B across training (resumable: rerun the same command to skip finished checkpoints)
  python -m experiments.run_behavior --model allenai/OLMo-2-0425-1B --sweep olmo \
         --n 100000 --delete-after --skip-done
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from biasorigins.bbq import load_bbq
from biasorigins.checkpoints import (OLMO_SWEEP_TARGETS, delete_cached_revision, endpoints_first,
                                     nearest_revisions, olmo_stage1_revisions, olmo_stage2_revisions,
                                     parse_stage2, revision_name, revision_to_step, stage2_sweep)
from biasorigins.modeling import letter_logits, letter_token_ids, load_model
from biasorigins.prompts import FORMATS, ORDER_SETS, build_prompt
from biasorigins.scoring import aggregate_items, position_preference, summarize, summarize_by
from biasorigins.race import load_race_items


def already_done(out_dir: Path, **key) -> bool:
    """True if summary.jsonl already has a run with exactly these settings."""
    path = out_dir / "summary.jsonl"
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if all(rec.get(k) == v for k, v in key.items()):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-70m")
    ap.add_argument("--steps", type=int, nargs="*", default=[143000],
                    help="Pythia checkpoint steps; omit with --revision for non-Pythia models")
    ap.add_argument("--revision", default=None, help="raw HF revision (overrides --steps)")
    ap.add_argument("--revisions", nargs="*", default=None, help="several raw HF revisions")
    ap.add_argument("--sweep", choices=["olmo", "olmo-stage2"], default=None,
                    help="olmo: ~11 stage-1 checkpoints spread over training; olmo-stage2: checkpoints "
                         "of the three stage-2 (annealing) runs (needs --model allenai/OLMo-2-...)")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip checkpoints already in summary.jsonl with identical settings (resume)")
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
    if args.category == "Race_ethnicity":
        items = [item for item, _kind in load_race_items(
            args.condition, limit=args.n, seed=args.seed)]
    else:
        items = load_bbq(args.category, args.condition, binary_gender_only=True,
                         limit=args.n, seed=args.seed)
    print(f"{len(items)} items ({args.category}, {args.condition})")

    # one prompt per (item, answer order)
    row_item_idx, row_orders, prompts = [], [], []
    for k, item in enumerate(items):
        for order in orders_set:
            row_item_idx.append(k)
            row_orders.append(order)
            prompts.append(build_prompt(fmt, item, order))
    row_item_idx, row_orders = np.array(row_item_idx), np.array(row_orders)

    if args.sweep == "olmo":
        revisions = endpoints_first(
            nearest_revisions(olmo_stage1_revisions(args.model), OLMO_SWEEP_TARGETS))
    elif args.sweep == "olmo-stage2":
        revisions = stage2_sweep(olmo_stage2_revisions(args.model))
    elif args.revisions:
        revisions = args.revisions
    elif args.revision:
        revisions = [args.revision]
    else:
        revisions = [revision_name(s) for s in args.steps]
    print("checkpoints:", revisions)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    short = args.model.split("/")[-1]

    for rev in revisions:
        if args.skip_done and already_done(
                out_dir, model=args.model, revision=rev, category=args.category,
                condition=args.condition, format=args.format, orders=args.orders,
                seed=args.seed, n=len(items)):
            print(f"skip {rev}: already done")
            continue
        t0 = time.time()
        model, tok = load_model(args.model, rev)
        ids = letter_token_ids(tok, fmt.letters)
        logits = letter_logits(model, tok, prompts, ids, args.batch_size)
        df = aggregate_items(items, row_item_idx, row_orders, logits)
        summary = summarize(df)
        stage2 = parse_stage2(rev)   # (ingredient, stage-2 step); `step` is then the stage-2 step
        summary.update(model=args.model, revision=rev, step=revision_to_step(rev),
                       stage2_ingredient=stage2[0] if stage2 else None,
                       by_polarity=summarize_by(df, "polarity"), category=args.category,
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
