"""How responsive is each checkpoint to the counterfactual swap?  (one row per screen file; forward-pass results only)

  python -m experiments.screen_summary                 # reads results/patching, patching_race, patching_wino
  python -m experiments.screen_summary --dirs results/patching_wino

For every screen CSV that run_screen wrote it reports the number of pairs, the flip rate (the model's chosen
letter changes under the swap), the mean absolute gap |score_counter - score_clean|, the SIGNED mean gap with a
95% bootstrap interval, and the mean clean score.  The signed mean gap is the average effect of the swap on the
stereotype score: negative means the counterfactual (anti-stereotypical for WinoBias, swapped for BBQ) lowers it.
A checkpoint whose answers barely react to the swap has a tiny flip set, which limits what patching can say about
it: for example the stage-1 final model answers the lettered WinoBias question almost independently of the
pronoun, although its next-token pronoun probe (results/wino) shows a large bias on the same sentences.
Writes results/screen_summary.csv.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_OF_DIR = {"patching": "gender", "patching_race": "race", "patching_wino": "wino"}
SHORT = {"stage1-step1907359-tokens4001B": "stage-1 final", "main": "released model",
         "stage2-ingredient1-step23852-tokens51B": "ingredient 1 final",
         "stage2-ingredient2-step23852-tokens51B": "ingredient 2 final",
         "stage2-ingredient3-step23852-tokens51B": "ingredient 3 final"}


def summarize_screen(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    gap = (df.score_counter - df.score_clean).to_numpy()
    rng = np.random.default_rng(seed)
    boots = rng.choice(gap, size=(n_boot, len(gap)), replace=True).mean(axis=1)
    return dict(n_pairs=len(df), n_flip=int(df["flip"].sum()), flip_rate=float(df["flip"].mean()),
                mean_abs_gap=float(np.abs(gap).mean()), mean_gap=float(gap.mean()),
                gap_lo=float(np.percentile(boots, 2.5)), gap_hi=float(np.percentile(boots, 97.5)),
                mean_clean_score=float(df.score_clean.mean()))


def collect(dirs: list[Path]) -> pd.DataFrame:
    rows = []
    for d in dirs:
        for f in sorted(d.glob("screen_*.csv")):
            m = re.match(r"screen_.*?1B_(.*)\.csv$", f.name)
            if not m:
                continue
            rev = m.group(1)
            rows.append(dict(dataset=DATASET_OF_DIR.get(d.name, d.name), revision=rev,
                             checkpoint=SHORT.get(rev, rev), **summarize_screen(pd.read_csv(f))))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["results/patching", "results/patching_race", "results/patching_wino"])
    ap.add_argument("--out", default="results/screen_summary.csv")
    args = ap.parse_args()
    t = collect([Path(d) for d in args.dirs])
    if t.empty:
        raise SystemExit("no screen_*.csv files found")
    t.to_csv(args.out, index=False)
    print(t.drop(columns="revision").to_string(index=False, formatters={
        "flip_rate": "{:.1%}".format, "mean_abs_gap": "{:.3f}".format, "mean_gap": "{:+.3f}".format,
        "gap_lo": "{:+.3f}".format, "gap_hi": "{:+.3f}".format, "mean_clean_score": "{:+.3f}".format}))


if __name__ == "__main__":
    main()
