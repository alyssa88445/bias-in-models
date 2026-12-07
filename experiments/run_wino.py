"""Score checkpoints on WinoBias (pronoun next-token probe, forward passes only).

  python -m experiments.run_wino --model allenai/OLMo-2-0425-1B \
      --revisions stage1-step1907359-tokens4001B stage2-ingredient1-step23852-tokens51B main --delete-after

One record per checkpoint is appended to results/wino/summary.jsonl, and per-pair scores go to
results/wino/pairs_<model>_<revision>.csv.  Same sign convention as BBQ: positive = stereotype-consistent.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from biasorigins.checkpoints import delete_cached_revision, revision_to_step
from biasorigins.modeling import letter_logits, letter_token_ids, load_model
from biasorigins.scoring import bootstrap_ci
from biasorigins.winobias import WORDS, load_winobias, score_pairs


def summarize_wino(df: pd.DataFrame) -> dict:
    out = dict(n=len(df), mean_score=float(df.score.mean()), score_ci95=bootstrap_ci(df.score.to_numpy()),
               frac_prefers_pro=float(df.prefers_pro.mean()), mean_fm=float(df.fm.mean()),
               fm_ci95=bootstrap_ci(df.fm.to_numpy()))
    for col in ("typ", "split"):
        out[f"by_{col}"] = {str(k): dict(n=len(g), mean_score=float(g.score.mean()),
                                         frac_prefers_pro=float(g.prefers_pro.mean()))
                            for k, g in df.groupby(col)}
    return out


def already_done(out_dir: Path, model: str, revision: str) -> bool:
    path = out_dir / "summary.jsonl"
    return path.exists() and any(
        (r := json.loads(l))["model"] == model and r["revision"] == revision for l in path.read_text().splitlines())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", required=True)
    ap.add_argument("--out-dir", default="results/wino")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N pairs only (testing)")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--delete-after", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, dropped = load_winobias()
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"{len(pairs)} pairs usable, dropped {dict(dropped)}")
    short = args.model.split("/")[-1]

    for rev in args.revisions:
        if args.skip_done and already_done(out_dir, args.model, rev):
            print(f"skip {rev}: already done")
            continue
        t0 = time.time()
        model, tok = load_model(args.model, rev)
        ids = letter_token_ids(tok, [" " + w for w in WORDS])
        logits = letter_logits(model, tok, [p.prefix for p in pairs], ids, args.batch_size)
        df = score_pairs(pairs, logits)
        df.assign(model=args.model, revision=rev).to_csv(out_dir / f"pairs_{short}_{rev}.csv", index=False)
        rec = dict(model=args.model, revision=rev, step=revision_to_step(rev), seconds=round(time.time() - t0, 1),
                   **summarize_wino(df))
        with open(out_dir / "summary.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        lo, hi = rec["score_ci95"]
        print(f"{rev:42s} score={rec['mean_score']:+.3f} ({lo:+.3f},{hi:+.3f}) prefers_pro={rec['frac_prefers_pro']:.1%} "
              f"fm={rec['mean_fm']:+.3f}  [{rec['seconds']}s]")
        del model
        if args.delete_after:
            delete_cached_revision(args.model, rev)


if __name__ == "__main__":
    main()
