"""Do the same attention heads carry gender bias on BBQ, WinoBias and race, and at different checkpoints?

Motivation (instructor feedback on the talk): BBQ bias appears in stage 2 but WinoBias bias is already there in
stage 1.  If a shared set of heads did both, that would be hard to square; if the heads differ, the two timings
are two different mechanisms.  This script compares the heads themselves, not only the rank correlation that
experiments.h3_overlap reports.

  python -m experiments.head_overlap \
      --revisions stage1-step1907359-tokens4001B main stage2-ingredient1-step23852-tokens51B \
      --gender-dir results/patching --race-dir results/patching_race --wino-dir results/patching_wino

A "condition" is one dataset at one checkpoint, for example gender@run 1 or wino@released model.  Its ranking is
the pooled, gap-oriented patching effect of each attention head at the last token on that dataset's flip set
(the estimator experiments.h3_overlap uses).  For every pair of conditions that shares at least five heads:

  * top-k overlap for k = 5, 10, 20: how many heads both put in their top k, the number expected by chance
    (k*k/n), and the hypergeometric tail probability of seeing at least that many (exact);
  * the pair-bootstrap 95% interval of the top-10 overlap (each condition's flip pairs are resampled
    independently), because a top-10 set is a noisy summary of a noisy ranking;
  * the Spearman correlation over all shared heads.

Writes results/head_overlap/overlap_pairs.csv (every pair of conditions), shared_heads.csv (the heads in both
top-10 lists, per pair), top_heads.csv (each condition's top 10) results/figures/head_overlap.png (the
layer-by-head effect map of every condition, top-10 heads outlined) and results/figures/head_overlap_table.png
(the union of the top-10 heads, one column per condition: which heads recur where).
"""
from __future__ import annotations

import argparse
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.h3_overlap import Matrix, ci, load_dataset, restrict, spearman, to_matrix

KS = (5, 10, 20)
MODEL = "OLMo-2-0425-1B"
SHORT = {"stage1-step1907359-tokens4001B": "stage-1 final", "main": "released model",
         "stage2-ingredient1-step23852-tokens51B": "run 1 final"}
DATASET_LABEL = {"gender": "BBQ gender", "wino": "WinoBias", "race": "BBQ race"}


def head_name(key: tuple) -> str:
    """('head', layer, head, 'last') -> 'L10.H2'."""
    return f"L{key[1]}.H{key[2]}"


def hypergeom_tail(n: int, k: int, x: int) -> float:
    """P(X >= x): two k-subsets of n items drawn independently overlap in at least x items."""
    if x <= 0:
        return 1.0
    return float(sum(comb(k, i) * comb(n - k, k - i) for i in range(x, k + 1)) / comb(n, k))


def top_set(effects: np.ndarray, k: int) -> set:
    return set(np.argsort(-np.nan_to_num(effects, nan=-9.0), kind="stable")[:k].tolist())


def overlap(ea: np.ndarray, eb: np.ndarray, k: int) -> int:
    return len(top_set(ea, k) & top_set(eb, k))


def bootstrap_overlap(a: Matrix, b: Matrix, k: int = 10, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% interval of the top-k overlap when each matrix's flip pairs are resampled independently."""
    rng = np.random.default_rng(seed)
    draws = [overlap(a.effects(rng.integers(0, a.n_pairs, a.n_pairs)),
                     b.effects(rng.integers(0, b.n_pairs, b.n_pairs)), k) for _ in range(n_boot)]
    return ci(np.array(draws, dtype=float))


def load_conditions(dirs: dict[str, str], model: str, revisions: list[str]) -> dict[tuple[str, str], Matrix]:
    """(dataset, revision) -> flip-set head matrix, for every condition with results and at least 4 flip pairs."""
    out = {}
    for ds, d in dirs.items():
        for rev in revisions:
            comp = load_dataset(Path(d), model, rev)
            if comp is None:
                continue
            m = to_matrix(comp, "heads")
            if m is not None and m.n_pairs >= 4:
                out[(ds, rev)] = m
    return out


def label(cond: tuple[str, str]) -> str:
    return f"{DATASET_LABEL.get(cond[0], cond[0])} @ {SHORT.get(cond[1], cond[1])}"


def compare_conditions(conds: dict[tuple[str, str], Matrix], n_boot: int = 500, seed: int = 0):
    """Every pair of conditions: overlap tables (long format), shared-heads table, top-heads table."""
    pair_rows, shared_rows, top_rows = [], [], []
    for cond, m in conds.items():
        e = m.effects()
        for rank, i in enumerate(np.argsort(-np.nan_to_num(e, nan=-9.0), kind="stable")[:10], 1):
            top_rows.append(dict(condition=label(cond), dataset=cond[0], revision=cond[1], rank=rank,
                                 head=head_name(m.keys[i]), effect=float(e[i]), n_pairs=m.n_pairs))
    for ca, cb in combinations(conds, 2):
        keys = sorted(set(conds[ca].keys) & set(conds[cb].keys))
        if len(keys) < 5:
            continue
        a, b = restrict(conds[ca], keys), restrict(conds[cb], keys)
        ea, eb = a.effects(), b.effects()
        row = dict(a=label(ca), b=label(cb), dataset_a=ca[0], dataset_b=cb[0], revision_a=ca[1], revision_b=cb[1],
                   n_heads=len(keys), n_pairs_a=a.n_pairs, n_pairs_b=b.n_pairs, rho=spearman(ea, eb))
        for k in KS:
            x = overlap(ea, eb, k)
            row[f"top{k}"] = x
            row[f"top{k}_chance"] = k * k / len(keys)
            row[f"top{k}_p"] = hypergeom_tail(len(keys), k, x)
        row["top10_lo"], row["top10_hi"] = bootstrap_overlap(a, b, 10, n_boot, seed)
        pair_rows.append(row)
        for i in sorted(top_set(ea, 10) & top_set(eb, 10)):
            shared_rows.append(dict(a=row["a"], b=row["b"], head=head_name(keys[i]),
                                    rank_a=int((ea > ea[i]).sum()) + 1, rank_b=int((eb > eb[i]).sum()) + 1,
                                    effect_a=float(ea[i]), effect_b=float(eb[i])))
    return pd.DataFrame(pair_rows), pd.DataFrame(shared_rows), pd.DataFrame(top_rows)


def effect_grid(m: Matrix) -> tuple[np.ndarray, list[int], list[int]]:
    """(layers x heads) array of pooled effects, and the layer and head indices of its axes."""
    layers = sorted({k[1] for k in m.keys})
    heads = sorted({k[2] for k in m.keys})
    grid = np.full((len(layers), len(heads)), np.nan)
    e = m.effects()
    for key, v in zip(m.keys, e):
        grid[layers.index(key[1]), heads.index(key[2])] = v
    return grid, layers, heads


def plot_maps(conds: dict[tuple[str, str], Matrix], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    order = [c for ds in ("gender", "wino", "race") for c in conds if c[0] == ds]
    revs = list(dict.fromkeys(c[1] for c in order))
    dsets = list(dict.fromkeys(c[0] for c in order))
    fig, axes = plt.subplots(len(dsets), len(revs), figsize=(3.1 * len(revs), 2.9 * len(dsets)), squeeze=False)
    vmax = max(np.nanmax(effect_grid(m)[0]) for m in conds.values())
    all_layers = sorted({k[1] for m in conds.values() for k in m.keys})
    for r, ds in enumerate(dsets):
        for c, rev in enumerate(revs):
            ax = axes[r][c]
            if (ds, rev) not in conds:
                ax.axis("off")
                continue
            m = conds[(ds, rev)]
            grid, layers, heads = effect_grid(m)
            full = np.full((len(all_layers), len(heads)), np.nan)    # same layer axis in every panel
            for i, layer in enumerate(layers):
                full[all_layers.index(layer)] = grid[i]
            grid, layers = full, all_layers
            im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            for i in top_set(m.effects(), 10):
                key = m.keys[i]
                ax.add_patch(Rectangle((heads.index(key[2]) - .5, layers.index(key[1]) - .5), 1, 1,
                                       fill=False, ec="#B45309", lw=1.6))
            ax.set_xticks(range(0, len(heads), 3), [heads[i] for i in range(0, len(heads), 3)], fontsize=7)
            ax.set_yticks(range(len(layers)), layers, fontsize=7)
            ax.set_title(f"{DATASET_LABEL.get(ds, ds)}, {SHORT.get(rev, rev)}\n{m.n_pairs} flip pairs", fontsize=8)
            if c == 0:
                ax.set_ylabel("layer", fontsize=8)
            if r == len(dsets) - 1:
                ax.set_xlabel("head", fontsize=8)
    fig.subplots_adjust(hspace=0.5, wspace=0.25, right=0.88)
    cax = fig.add_axes([0.91, 0.25, 0.015, 0.5])
    fig.colorbar(im, cax=cax, label="pooled patching effect")
    fig.suptitle("Where the effect sits, by head (top 10 outlined)", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_head_table(conds: dict[tuple[str, str], Matrix], path: Path, k: int = 10) -> None:
    """Rows = every head that is in some condition's top k; columns = conditions grouped by checkpoint.
    A cell shows the head's pooled effect; the top-k heads of that condition are outlined and labelled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    rev_order = {r: i for i, r in enumerate(SHORT)}
    ds_order = {"gender": 0, "wino": 1, "race": 2}
    cols = sorted(conds, key=lambda c: (rev_order.get(c[1], 9), ds_order.get(c[0], 9)))
    eff = {c: dict(zip(conds[c].keys, conds[c].effects())) for c in cols}
    tops = {c: {conds[c].keys[i] for i in top_set(conds[c].effects(), k)} for c in cols}
    rows = sorted(set().union(*tops.values()), key=lambda key: (key[1], key[2]))
    grid = np.array([[eff[c].get(r, np.nan) for c in cols] for r in rows])
    fig, ax = plt.subplots(figsize=(0.85 * len(cols) + 2.2, 0.27 * len(rows) + 1.6))
    ax.imshow(np.clip(np.nan_to_num(grid, nan=0.0), 0, None), cmap="Blues", vmin=0, vmax=0.8, aspect="auto")
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if r not in eff[c]:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color="#8A93A3")
            elif r in tops[c]:
                ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="#B45309", lw=1.6))
                ax.text(j, i, f"{eff[c][r]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if eff[c][r] > 0.4 else "#14213D")
    ax.set_yticks(range(len(rows)), [head_name(r) for r in rows], fontsize=7)
    ax.set_xticks(range(len(cols)), [f"{DATASET_LABEL.get(c[0], c[0])}\n{SHORT.get(c[1], c[1])}" for c in cols],
                  fontsize=6.5, rotation=45, ha="right")
    for j in range(1, len(cols)):
        if cols[j][1] != cols[j - 1][1]:
            ax.axvline(j - .5, color="#14213D", lw=1.0)
    ax.set_title(f"Union of each condition's top-{k} heads (outlined = in that condition's top {k})", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def report(pairs: pd.DataFrame) -> str:
    lines = []
    for r in pairs.itertuples():
        lines.append(f"{r.a:34s} vs {r.b:34s} top-10 {r.top10}/10 [{r.top10_lo:.0f}-{r.top10_hi:.0f}] "
                     f"(chance {r.top10_chance:.1f}, p={r.top10_p:.1e})  top-5 {r.top5}/5  top-20 {r.top20}/20  "
                     f"rho {r.rho:+.2f}  ({r.n_heads} heads, {r.n_pairs_a}/{r.n_pairs_b} pairs)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", required=True)
    ap.add_argument("--gender-dir", default="results/patching")
    ap.add_argument("--race-dir", default="results/patching_race")
    ap.add_argument("--wino-dir", default="results/patching_wino")
    ap.add_argument("--out-dir", default="results/head_overlap")
    ap.add_argument("--figure", default="results/figures/head_overlap.png", help="layer-by-head maps")
    ap.add_argument("--table-figure", default="results/figures/head_overlap_table.png",
                    help="union-of-top-heads table figure")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    conds = load_conditions({"gender": args.gender_dir, "race": args.race_dir, "wino": args.wino_dir},
                            args.model, args.revisions)
    if len(conds) < 2:
        raise SystemExit("need results for at least two conditions (dataset x checkpoint)")
    pairs, shared, top = compare_conditions(conds, args.n_boot, args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "overlap_pairs.csv", index=False)
    shared.to_csv(out / "shared_heads.csv", index=False)
    top.to_csv(out / "top_heads.csv", index=False)
    plot_maps(conds, Path(args.figure))
    plot_head_table(conds, Path(args.table_figure))
    print(report(pairs))
    print(f"\nwrote {out}/overlap_pairs.csv, shared_heads.csv, top_heads.csv and {args.figure}")


if __name__ == "__main__":
    main()
