"""H1 concentration: how few components carry half of the patching effect?

  python -m experiments.h1_concentration \
      --revisions stage2-ingredient1-step23852-tokens51B main stage1-step1907359-tokens4001B

H1 (docs/design.md section 5): at most 10% of heads+MLPs account for at least 50% of the patching effect.

Components = every head patched at the last token (layers 6-15, 16 per layer = 160) plus the 16 MLP outputs at the
last token, scored on the pairs that have head results (the flip set).  Each component's effect is the |gap|-weighted
mean of per-pair normalized effects, as in repool_components.py:

    effect_c = sum_i sign(gap_i) * (patched_ic - clean_i) / sum_i |gap_i|

Components are ranked by effect and the answer is the smallest set whose positive effects add up to at least half of
the summed positive effect.  Caveat: effects are not additive (the positive effects sum to more than the gap), so
"share of the sum" is a proxy, not a share of the gap.  The interval is a bootstrap over pairs that re-ranks the
components in every draw.  Use --dataset race for the race results (reads results/patching_race).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_components import components_path

THRESHOLD = 0.10
SHARE = 0.5


def components_for_share(effects: np.ndarray, share: float = SHARE) -> int:
    """Smallest number of components whose positive effects add up to `share` of the total positive effect."""
    pos = np.sort(np.clip(effects, 0, None))[::-1]
    total = pos.sum()
    if total <= 0:
        return 0
    return int((np.cumsum(pos) / total < share).sum() + 1)


def pair_matrix(comp: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(pairs x components of sign(gap)*delta, |gap| per pair, component labels) for flip pairs that have head
    results, heads and MLP outputs at the last token."""
    f = comp[(comp.stratum == "flip") & (comp.pos_name == "last") & comp["kind"].isin(["head", "mlp"])]
    head_pairs = f[f["kind"] == "head"].example_id.unique()
    f = f[f.example_id.isin(head_pairs)].copy()
    f["label"] = np.where(f["kind"] == "head", "L" + f.layer.astype(int).astype(str) + ".H" + f["head"].fillna(-1).astype(int).astype(str),
                          "MLP" + f.layer.astype(int).astype(str))
    gap = f.score_counter - f.score_clean
    f["signed"] = np.sign(gap) * (f.score_patched - f.score_clean)
    f["absgap"] = gap.abs()
    mat = f.pivot_table(index="example_id", columns="label", values="signed", aggfunc="first")
    mat = mat.dropna(axis=0, how="any")  # pairs missing any component would bias a column
    absgap = f.groupby("example_id").absgap.first().reindex(mat.index).to_numpy()
    return mat, absgap, mat.columns.to_numpy()


def concentration(comp: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    mat, absgap, labels = pair_matrix(comp)
    vals = mat.to_numpy()
    eff = vals.sum(axis=0) / absgap.sum()
    n_comp = len(labels)
    k = components_for_share(eff)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        boot.append(components_for_share(vals[idx].sum(axis=0) / absgap[idx].sum()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    order = np.argsort(-eff)
    return dict(n_pairs=len(vals), n_components=n_comp, k=k, share=k / n_comp, lo=lo / n_comp, hi=hi / n_comp,
                positive_sum=float(np.clip(eff, 0, None).sum()), top=[(labels[i], float(eff[i])) for i in order[:5]],
                supported=bool(k / n_comp <= THRESHOLD))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", required=True)
    ap.add_argument("--dataset", choices=["gender", "race"], default="gender")
    ap.add_argument("--out-dir", default=None, help="default: results/patching (gender) or results/patching_race")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    out = Path(args.out_dir or ("results/patching_race" if args.dataset == "race" else "results/patching"))
    rows = []
    for rev in args.revisions:
        r = concentration(pd.read_csv(components_path(out, args.model, rev)), args.n_boot)
        rows.append(dict(revision=rev, **{k: v for k, v in r.items() if k != "top"}))
        print(f"\n== {rev}: {r['n_pairs']} flip pairs, {r['n_components']} components")
        print(f"   {r['k']} components ({r['share']:.1%}, bootstrap 95% CI {r['lo']:.1%}-{r['hi']:.1%}) hold half of the "
              f"positive effect; positive effects sum to {r['positive_sum']:.2f} of the gap; "
              f"H1 {'supported' if r['supported'] else 'NOT supported'} at <= {THRESHOLD:.0%}")
        print("   top:", ", ".join(f"{n} {e:+.2f}" for n, e in r["top"]))
    pd.DataFrame(rows).to_csv(out / "h1_concentration.csv", index=False)
    print(f"\nsaved {out / 'h1_concentration.csv'}")


if __name__ == "__main__":
    main()
