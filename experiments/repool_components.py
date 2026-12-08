"""Re-pool head effects with |gap| weights, for checkpoints whose gaps have mixed signs.

  python -m experiments.repool_components --revisions stage1-step1907359-tokens4001B \
      stage2-ingredient1-step23852-tokens51B --min-gap 0.0 0.2

summarize_components.py pools as  sum(patched - clean) / sum(counter - clean)  (ratio of sums).  That is
stable when all pairs push the same way, but when positive and negative gaps cancel the denominator
approaches 0 and the estimate and its interval blow up (the stage-1 final: head pairs have 36 positive and 44
negative gaps, sum of gaps -1.7 against sum of |gaps| 13.3).  Here each pair is oriented by the sign of its gap:

    effect = sum_i sign(gap_i) * (patched_i - clean_i) / sum_i |gap_i|

which is the |gap|-weighted mean of the per-pair normalized effects.  It cannot cancel, and equals the ratio
of sums whenever all gaps share a sign.  `--min-gap` keeps only pairs with |gap| at or above the threshold.
Intervals are bootstrap over pairs.  Use `compare` output with care: the two checkpoints' gaps differ in
scale (stage-1 final head pairs have median |gap| 0.15, the ingredient-1 final 0.64), so equal effects do
not mean equal absolute changes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_components import components_path


def abs_weighted(delta: np.ndarray, gap: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """(estimate, lo, hi): sum(sign(gap)*delta) / sum(|gap|), bootstrap over rows."""
    num, den = np.sign(gap) * delta, np.abs(gap)
    est = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def head_table(comp: pd.DataFrame, min_gap: float = 0.0, n_boot: int = 1000) -> pd.DataFrame:
    """Per-head |gap|-weighted effect (flip pairs, last token) with intervals."""
    d = comp[(comp["kind"] == "head") & (comp["stratum"] == "flip")]
    d = d.assign(delta=d.score_patched - d.score_clean, gap=d.score_counter - d.score_clean)
    d = d[d.gap.abs() >= min_gap]
    rows = []
    for (layer, head), g in d.groupby(["layer", "head"]):
        est, lo, hi = abs_weighted(g.delta.to_numpy(), g.gap.to_numpy(), n_boot)
        rows.append(dict(layer=int(layer), head=int(head), n=len(g), effect=est, lo=lo, hi=hi))
    return pd.DataFrame(rows).sort_values("effect", ascending=False).reset_index(drop=True)


def heads_for_half(table: pd.DataFrame) -> int:
    pos = table.effect.clip(lower=0).sort_values(ascending=False)
    if pos.sum() <= 0:
        return 0
    return int(((pos.cumsum() / pos.sum()) < 0.5).sum() + 1)


def compare(a: pd.DataFrame, b: pd.DataFrame, top: int = 10) -> dict:
    """Rank agreement between two head tables: Spearman over all shared heads, top-`top` overlap."""
    m = a.merge(b, on=["layer", "head"], suffixes=("_a", "_b"))
    rho = float(m.effect_a.rank().corr(m.effect_b.rank())) if len(m) > 2 else float("nan")
    ta = {(int(l), int(h)) for l, h in a.head(top)[["layer", "head"]].to_numpy()}
    tb = {(int(l), int(h)) for l, h in b.head(top)[["layer", "head"]].to_numpy()}
    return dict(n_heads=len(m), spearman=rho, top_overlap=sorted(ta & tb), top=top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", required=True)
    ap.add_argument("--min-gap", type=float, nargs="+", default=[0.0])
    ap.add_argument("--out-dir", default="results/patching")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    out = Path(args.out_dir)
    short = args.model.split("/")[-1]
    for mg in args.min_gap:
        tables = {}
        for rev in args.revisions:
            comp = pd.read_csv(components_path(out, args.model, rev))
            t = head_table(comp, mg, args.n_boot)
            tables[rev] = t
            t.to_csv(out / f"repool_heads_{short}_{rev}_mingap{mg:g}.csv", index=False)
            print(f"\n== {rev}  min|gap| {mg:g}: {t.n.max() if len(t) else 0} pairs, "
                  f"{heads_for_half(t)} of {len(t)} heads cover half the positive effect")
            for r in t.head(8).itertuples():
                sig = "  *" if r.lo > 0 else ""
                print(f"    L{r.layer}.H{r.head}: {r.effect:+.3f} ({r.lo:+.3f}, {r.hi:+.3f}){sig}")
        if len(args.revisions) == 2:
            c = compare(*tables.values())
            print(f"\n  agreement of the two rankings: Spearman {c['spearman']:+.2f} over {c['n_heads']} heads; "
                  f"shared heads in each top {c['top']}: {c['top_overlap']}")
    print("\n  (* = interval excludes 0)")


if __name__ == "__main__":
    main()
