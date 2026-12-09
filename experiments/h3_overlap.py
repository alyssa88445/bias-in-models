"""H3: do the same components matter on different datasets?  (forward-pass results only; no model needed)

H3 (docs/design.md): component-importance rankings on BBQ-gender correlate with those on
WinoBias more than BBQ-gender correlates with BBQ-race.

  python -m experiments.h3_overlap --model allenai/OLMo-2-0425-1B \
      --revisions stage2-ingredient1-step23852-tokens51B main \
      --gender-dir results/patching --race-dir results/patching_race [--wino-dir results/patching_wino]

Each dir holds run_screen / run_components output for one dataset (same CSV schema).  A dataset's
"ranking" is the pooled normalized effect of every component on its FLIP SET: sum(delta)/sum(gap), the
estimator summarize_components uses, except that each pair is first oriented so its gap is positive
(delta and gap both multiplied by sign(gap)).  Without that, flip pairs whose swaps push the score in
opposite directions cancel in the denominator and the pooled estimate explodes on noise.  Two
component groups are compared separately:
  heads   attention heads at the `last` token (the layers --head-layers covered, same for all datasets)
  blocks  attention-block and MLP outputs per layer at `name` and `last` positions
Residual-stream curves are left out on purpose: they fall monotonically with depth in every dataset,
so they correlate across datasets whatever the mechanism is.

Reported per pair of datasets and group: Spearman rho over components with a 95% bootstrap interval
(pairs resampled within each dataset independently), the top-10 overlap, each dataset's split-half
reliability (how well a ranking reproduces itself on half the pairs, Spearman-Brown corrected) and the
noise-corrected rho = rho / sqrt(rel_x * rel_y).  A low raw rho between two noisy rankings is NOT evidence
that the mechanisms differ; compare the corrected value and read the intervals.

H3 verdict (needs --wino-dir): rho(gender, wino) - rho(gender, race) with a paired bootstrap interval,
plus whether rho(gender, wino) exceeds the placeholder 0.5.  Without WinoBias only gender-vs-race is reported.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_components import components_path
from experiments.run_screen import screen_path

GROUPS = ("heads", "blocks")
TOP_K = 10


@dataclass
class Matrix:
    """delta[p, c] = score_patched - score_clean for pair p, component c; gap[p] = score_counter - score_clean."""
    keys: list
    delta: np.ndarray
    gap: np.ndarray

    def effects(self, idx: np.ndarray | None = None) -> np.ndarray:
        d, g = (self.delta, self.gap) if idx is None else (self.delta[idx], self.gap[idx])
        den = g.sum()
        return d.sum(axis=0) / den if abs(den) > 1e-12 else np.full(d.shape[1], np.nan)

    @property
    def n_pairs(self) -> int:
        return len(self.gap)


def group_rows(comp: pd.DataFrame, group: str) -> pd.DataFrame:
    if group == "heads":
        return comp[(comp.kind == "head") & (comp.pos_name == "last")]
    return comp[comp.kind.isin(["attn", "mlp"])]


def to_matrix(comp: pd.DataFrame, group: str) -> Matrix | None:
    """Flip-set rows of one group as a complete pairs x components matrix (pairs missing any component dropped)."""
    d = group_rows(comp[comp.stratum == "flip"], group)
    if d.empty:
        return None
    d = d.assign(key=list(zip(d.kind, d.layer.astype(int), d["head"].fillna(-1).astype(int), d.pos_name)),
                 delta=d.score_patched - d.score_clean, gap=d.score_counter - d.score_clean)
    wide = d.pivot_table(index="example_id", columns="key", values="delta", aggfunc="first").dropna()
    if wide.empty:
        return None
    gap = d.groupby("example_id").gap.first().loc[wide.index].to_numpy()
    sign = np.sign(gap)    # orient every pair so its gap is positive (see module docstring)
    return Matrix(list(wide.columns), wide.to_numpy() * sign[:, None], gap * sign)


def restrict(m: Matrix, keys: list) -> Matrix:
    pos = {k: i for i, k in enumerate(m.keys)}
    return Matrix(keys, m.delta[:, [pos[k] for k in keys]], m.gap)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return float("nan")
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def split_half_reliability(m: Matrix, n_splits: int = 200, seed: int = 0) -> float:
    """Spearman-Brown corrected rank correlation between two random halves of the pairs."""
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_splits):
        perm = rng.permutation(m.n_pairs)
        h = m.n_pairs // 2
        rhos.append(spearman(m.effects(perm[:h]), m.effects(perm[h:2 * h])))
    rho = float(np.nanmean(rhos))
    return 2 * rho / (1 + rho) if rho > -1 else float("nan")


def bootstrap_rho(mats: dict[str, Matrix], pairs: list[tuple[str, str]], n_boot: int = 500, seed: int = 0):
    """Per-iteration rho for each requested dataset pair; each dataset's pairs are resampled independently."""
    rng = np.random.default_rng(seed)
    out = {p: [] for p in pairs}
    for _ in range(n_boot):
        eff = {k: m.effects(rng.integers(0, m.n_pairs, m.n_pairs)) for k, m in mats.items()}
        for a, b in pairs:
            out[(a, b)].append(spearman(eff[a], eff[b]))
    return {p: np.array(v) for p, v in out.items()}


def top_overlap(a: np.ndarray, b: np.ndarray, k: int = TOP_K) -> int:
    ta, tb = set(np.argsort(-np.nan_to_num(a, nan=-9))[:k]), set(np.argsort(-np.nan_to_num(b, nan=-9))[:k])
    return len(ta & tb)


def ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))


def load_dataset(out_dir: Path, model: str, revision: str) -> pd.DataFrame | None:
    path = components_path(out_dir, model, revision)
    if not path.exists() or not screen_path(out_dir, model, revision).exists():
        return None
    return pd.read_csv(path)


def compare(datasets: dict[str, pd.DataFrame], n_boot: int = 500, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Pairwise table and (if gender, wino and race are all present) the H3 verdict, for one checkpoint."""
    rows, verdict = [], {}
    for group in GROUPS:
        mats = {k: to_matrix(c, group) for k, c in datasets.items()}
        mats = {k: m for k, m in mats.items() if m is not None and m.n_pairs >= 4}
        if len(mats) < 2:
            continue
        keys = sorted(set.intersection(*[set(m.keys) for m in mats.values()]))
        if len(keys) < 5:
            continue
        mats = {k: restrict(m, keys) for k, m in mats.items()}
        rel = {k: split_half_reliability(m, seed=seed) for k, m in mats.items()}
        pairs = list(combinations(sorted(mats), 2))
        boots = bootstrap_rho(mats, pairs, n_boot, seed)
        for a, b in pairs:
            ea, eb = mats[a].effects(), mats[b].effects()
            rho = spearman(ea, eb)
            lo, hi = ci(boots[(a, b)])
            den = np.sqrt(max(rel[a], 0) * max(rel[b], 0))
            rows.append(dict(group=group, a=a, b=b, n_components=len(keys),
                             n_pairs_a=mats[a].n_pairs, n_pairs_b=mats[b].n_pairs, rho=rho, lo=lo, hi=hi,
                             rel_a=rel[a], rel_b=rel[b],
                             rho_corrected=float(np.clip(rho / den, -1, 1)) if den > 0 else float("nan"),
                             top10_overlap=top_overlap(ea, eb)))
        need = {("gender", "wino"), ("gender", "race")}
        if need <= set(boots) or {("gender", "race"), ("gender", "wino")} <= set(boots):
            gw, gr = boots[("gender", "wino")], boots[("gender", "race")]
            diff = gw - gr
            verdict[group] = dict(rho_gw=spearman(mats["gender"].effects(), mats["wino"].effects()),
                                  rho_gr=spearman(mats["gender"].effects(), mats["race"].effects()),
                                  diff=float(np.nanmean(diff)), diff_ci=ci(diff),
                                  gw_above_half=float(np.nanmean(gw > 0.5)))
    return pd.DataFrame(rows), verdict


def report(revision: str, table: pd.DataFrame, verdict: dict, have: list[str]) -> str:
    lines = [f"\n=== {revision} === datasets with results: {', '.join(have)}"]
    if table.empty:
        return "\n".join(lines + ["  not enough overlapping results to compare (need >= 2 datasets, >= 4 flip pairs)"])
    for r in table.itertuples():
        lines.append(f"  [{r.group:6s}] {r.a} vs {r.b}: rho {r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]  "
                     f"noise-corrected {r.rho_corrected:+.2f}  reliability {r.rel_a:.2f}/{r.rel_b:.2f}  "
                     f"top-10 overlap {r.top10_overlap}/10  ({r.n_components} components, "
                     f"{r.n_pairs_a}/{r.n_pairs_b} pairs)")
    if "wino" not in have:
        lines.append("  H3 first half (gender vs WinoBias) not testable: no WinoBias component results "
                     "(--wino-dir). Only gender vs race is shown.")
    for g, v in verdict.items():
        lo, hi = v["diff_ci"]
        holds = lo > 0 and v["rho_gw"] > 0.5
        lines.append(f"  H3 [{g}]: rho(gender,wino)={v['rho_gw']:+.2f}, rho(gender,race)={v['rho_gr']:+.2f}, "
                     f"difference {v['diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]; share of bootstrap draws with "
                     f"rho(gender,wino) > 0.5: {v['gw_above_half']:.0%}  ->  "
                     f"{'supported' if holds else 'not supported / inconclusive'}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", default=["main"])
    ap.add_argument("--gender-dir", default="results/patching")
    ap.add_argument("--race-dir", default="results/patching_race")
    ap.add_argument("--wino-dir", default=None, help="run_screen/run_components-style output for WinoBias, if any")
    ap.add_argument("--out-dir", default="results/h3")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dirs = {"gender": args.gender_dir, "race": args.race_dir}
    if args.wino_dir:
        dirs["wino"] = args.wino_dir
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for rev in args.revisions:
        data = {k: load_dataset(Path(d), args.model, rev) for k, d in dirs.items()}
        missing = [k for k, v in data.items() if v is None]
        data = {k: v for k, v in data.items() if v is not None}
        table, verdict = compare(data, args.n_boot, args.seed)
        print(report(rev, table, verdict, sorted(data)) + (f"\n  (no results for: {', '.join(missing)})" if missing else ""))
        if not table.empty:
            table.assign(revision=rev).to_csv(out_dir / f"overlap_{args.model.split('/')[-1]}_{rev}.csv", index=False)


if __name__ == "__main__":
    main()
