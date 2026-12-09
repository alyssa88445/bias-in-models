"""Add the female-minus-male preference (fm_diff) to results that were scored before it existed.

No model is run: it re-reads the per-item CSVs that run_behavior wrote, joins BBQ's group tags,
and rewrites summary.jsonl with the new fields.  Records that already have `mean_fm_diff`, or
whose CSV is missing, are left as they were.

  python -m experiments.rescore --results-dir results
  python -m experiments.rescore --results-dir results --out results/summary_rescored.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from biasorigins.bbq import load_bbq
from biasorigins.race import load_race_items
from biasorigins.scoring import add_gender_columns, summarize, summarize_by


def items_csv(results_dir: Path, rec: dict) -> Path:
    short = rec["model"].split("/")[-1]
    return results_dir / (f"items_{short}_{rec['revision']}_{rec['category']}_"
                          f"{rec['condition']}_{rec['format']}.csv")


def rescore_record(rec: dict, df: pd.DataFrame, items) -> dict:
    """Return `rec` with fm_diff fields (overall and per polarity) added from its item frame."""
    df = add_gender_columns(df, items)
    overall = summarize(df)
    out = dict(rec, mean_fm_diff=overall["mean_fm_diff"], fm_diff_ci95=overall["fm_diff_ci95"])
    out["by_polarity"] = summarize_by(df, "polarity")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None, help="write here instead of overwriting summary.jsonl")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    src = rd / "summary.jsonl"
    recs = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    items_cache: dict[tuple, list] = {}
    out_recs, changed = [], 0
    for rec in recs:
        csv = items_csv(rd, rec)
        if "mean_fm_diff" in rec or not csv.exists():
            out_recs.append(rec)
            continue
        if rec["category"] == "Race_ethnicity":
            out_recs.append(rec)
            continue
        key = (rec["category"], rec["condition"], rec["n"], rec["seed"])
        if key not in items_cache:   # same subset the run used: same limit and seed
            if rec["category"] == "Race_ethnicity":
                items_cache[key] = [item for item, _kind in load_race_items(
                    rec["condition"], limit=rec["n"], seed=rec["seed"])]
            else:
                items_cache[key] = load_bbq(rec["category"], rec["condition"],
                                            binary_gender_only=True, limit=rec["n"], seed=rec["seed"])
        df = pd.read_csv(csv)
        if len(df) != rec["n"]:
            raise SystemExit(f"{csv.name}: {len(df)} rows but the record says n={rec['n']}")
        new = rescore_record(rec, df, items_cache[key])
        out_recs.append(new)
        changed += 1
        print(f"{rec['revision']:34s} F-M preference {new['mean_fm_diff']:+.3f} "
              f"({new['fm_diff_ci95'][0]:+.3f}, {new['fm_diff_ci95'][1]:+.3f})")

    dest = Path(args.out) if args.out else src
    dest.write_text("".join(json.dumps(r) + "\n" for r in out_recs))
    print(f"rescored {changed} of {len(recs)} records -> {dest}")


if __name__ == "__main__":
    main()
