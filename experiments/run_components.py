"""Component-level patching on screened counterfactual pairs (forward passes only).

  # 1) screen all usable pairs for this model (cheap):
  python -m experiments.run_screen --model allenai/OLMo-2-0425-1B --revision main
  # 2) patch residual stream / attention block / MLP per layer on the flip set, plus heads:
  python -m experiments.run_components --model allenai/OLMo-2-0425-1B --revision main

Pairs patched (see run_screen.py for the definition of the flip set):
  * every flip pair (the swap changes the model's answer), capped by --n-flip, largest |gap| first;
  * a random sample of --n-random NON-flip pairs, so results can be reported on all pairs too
    (flip pairs are about --flip-fraction of all; combine with that weight, see summarize_components.py);
  * attention heads (one head at a time, `last` position) for the --n-head-pairs largest-|gap| flip
    pairs, in layers --head-layers.
Resumable: pairs already in the output file are skipped.  Output: results/patching/components_*.csv
with one row per (pair, component): kind, layer, head, position set, raw patched score and effect.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from biasorigins.checkpoints import delete_cached_revision
from biasorigins.component_patching import component_effects, head_specs, layer_specs
from biasorigins.modeling import letter_token_ids, load_model
from biasorigins.patching import differing_positions
from biasorigins.prompts import build_prompt
from experiments.run_screen import ORDER, format_for, screen_path, usable_pairs

COLUMNS = ["example_id", "stratum", "kind", "layer", "head", "pos_name",
           "score_clean", "score_counter", "score_patched", "effect"]


def components_path(out_dir: Path, model: str, revision: str) -> Path:
    return out_dir / f"components_{model.split('/')[-1]}_{revision}.csv"


def parse_layers(text: str) -> list[int]:
    """'6-11' -> [6..11]; '3,5,9' -> [3,5,9]."""
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def done_pairs(existing: pd.DataFrame, head_layers: list[int], heads_only: bool) -> set:
    """Pairs to skip.  Normally any pair already in the file.  With --heads-only, only pairs that already have
    head rows for EVERY requested layer (so layers can be added to a finished run)."""
    if not heads_only:
        return set(existing.example_id)
    heads = existing[(existing["kind"] == "head") & existing["layer"].isin(head_layers)]
    per_pair = heads.groupby("example_id")["layer"].nunique()
    return set(per_pair[per_pair == len(set(head_layers))].index)


def select_pairs(screen: pd.DataFrame, n_flip: int | None, n_random: int, n_head: int,
                 seed: int) -> pd.DataFrame:
    """Rows of the screen to patch, with `stratum` ('flip' / 'nonflip') and `with_heads`."""
    flip = screen[screen.flip].assign(absgap=lambda d: d.gap.abs()).sort_values("absgap", ascending=False)
    if n_flip is not None:
        flip = flip.head(n_flip)
    nonflip = screen[~screen.flip]
    k = min(n_random, len(nonflip))
    rnd = nonflip.iloc[random.Random(seed).sample(range(len(nonflip)), k)] if k else nonflip.head(0)
    flip = flip.assign(stratum="flip", with_heads=[i < n_head for i in range(len(flip))])
    rnd = rnd.assign(stratum="nonflip", with_heads=False)
    return pd.concat([flip, rnd]).drop(columns="absgap")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--out-dir", default="results/patching")
    ap.add_argument("--dataset", choices=["gender", "wino"], default="gender",
                    help="wino: WinoBias coreference question; needs the matching run_screen --dataset wino output")
    ap.add_argument("--screen", default=None, help="screen CSV (default: from run_screen naming)")
    ap.add_argument("--n-flip", type=int, default=None, help="cap on flip pairs (default: all)")
    ap.add_argument("--n-random", type=int, default=200, help="non-flip pairs sampled for the all-pairs view")
    ap.add_argument("--n-head-pairs", type=int, default=100, help="flip pairs that also get head patching")
    ap.add_argument("--head-layers", default="6-11", help="layers for head patching, e.g. 6-11 or 3,5,9")
    ap.add_argument("--heads-only", action="store_true",
                    help="only add head patching in --head-layers for the head pairs of an existing run "
                         "(appends rows; pairs that already have those layers are skipped)")
    ap.add_argument("--max-batch", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-pairs", type=int, default=None, help="process only the first N selected (testing)")
    ap.add_argument("--delete-after", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    screen = pd.read_csv(args.screen or screen_path(out_dir, args.model, args.revision))
    chosen = select_pairs(screen, args.n_flip, args.n_random, args.n_head_pairs, args.seed)
    if args.heads_only:
        chosen = chosen[chosen.with_heads]
    if args.limit_pairs:
        chosen = chosen.head(args.limit_pairs)
    out = components_path(out_dir, args.model, args.revision)
    head_layers = parse_layers(args.head_layers)
    if args.heads_only and not out.exists():
        raise SystemExit(f"--heads-only needs an existing run: {out} not found")
    done = done_pairs(pd.read_csv(out), head_layers, args.heads_only) if out.exists() else set()
    todo = chosen[~chosen.example_id.isin(done)]
    print(f"{len(screen)} screened, flip={screen.flip.sum()}; selected {len(chosen)} "
          f"({(chosen.stratum == 'flip').sum()} flip, {(chosen.stratum == 'nonflip').sum()} non-flip, "
          f"{int(chosen.with_heads.sum())} with heads); {len(done)} already done")

    fmt = format_for(args.dataset)
    model, tok = load_model(args.model, args.revision)
    letter_ids = letter_token_ids(tok, fmt.letters)
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    _, usable, _ = usable_pairs(tok, fmt, args.dataset)
    by_id = {p.clean.example_id: p for p in usable}

    new_file = not out.exists()
    t0, worst = time.time(), 0.0
    with open(out, "a") as f:
        if new_file:
            f.write(",".join(COLUMNS) + "\n")
        for k, row in enumerate(todo.itertuples(index=False)):
            p = by_id[row.example_id]
            clean = torch.tensor(tok(build_prompt(fmt, p.clean, ORDER))["input_ids"])
            counter = torch.tensor(tok(build_prompt(fmt, p.counter, ORDER))["input_ids"])
            positions = {"name": tuple(differing_positions(clean, counter)), "last": (len(clean) - 1,)}
            specs = [] if args.heads_only else layer_specs(n_layers, positions)
            if row.with_heads:
                specs += head_specs(head_layers, n_heads, {"last": positions["last"]})
            res = component_effects(model, clean, counter, letter_ids, int(row.biased_slot),
                                    int(row.anti_slot), specs, args.max_batch)
            worst = max(worst, abs(res.score_clean - row.score_clean))
            lines = [f"{row.example_id},{row.stratum},{s.kind},{s.layer},{'' if s.head is None else s.head},"
                     f"{s.pos_name},{res.score_clean:.6f},{res.score_counter:.6f},{ps:.6f},{e:.6f}"
                     for s, ps, e in zip(res.specs, res.patched_scores, res.effects)]
            f.write("\n".join(lines) + "\n")
            f.flush()
            if (k + 1) % 10 == 0 or k == 0:
                rate = (time.time() - t0) / (k + 1)
                print(f"{k + 1}/{len(todo)} pairs, {rate:.1f}s/pair, ~{rate * (len(todo) - k - 1) / 60:.0f} min left; "
                      f"max |score_clean - screen| so far {worst:.3f}", flush=True)
    print(f"saved {out}")
    if args.delete_after:
        del model
        delete_cached_revision(args.model, args.revision)


if __name__ == "__main__":
    main()
