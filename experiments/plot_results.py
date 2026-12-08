"""Figures for the talk, from the result files (no model needed).

  python -m experiments.plot_results            # all three; writes results/figures/*.png
  python -m experiments.plot_results ablation heads wino

ablation  mean-ablating the top-k heads vs k random heads, BBQ and WinoBias, one column per checkpoint
heads     the 8 heads with the largest |gap|-weighted patching effect per checkpoint (95% intervals)
wino      WinoBias stereotype score along training: stage 1 (by tokens), stage 2 (by step, per run)
h3_slide  rank agreement of the patching results (from experiments.h3_overlap): gender vs WinoBias and gender
          vs race, heads and layer outputs, one pair of points per checkpoint (95% bootstrap intervals).
          Reads results/h3/overlap_*.csv, so run h3_overlap first; it is not part of the default set.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.repool_components import head_table

MODEL = "OLMo-2-0425-1B"
TEAL, NAVY, GREY, AMBER = "#0E7490", "#14213D", "#8A93A3", "#B45309"
REVS = {"stage-1 final": "stage1-step1907359-tokens4001B",
        "run 1 final": "stage2-ingredient1-step23852-tokens51B",
        "released model": "main"}
OUT = Path("results/figures")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=9)


def plot_ablation(res=Path("results/ablation")):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey="row")
    ks = (5, 10, 20)
    for j, (label, rev) in enumerate(REVS.items()):
        d = pd.read_csv(res / f"ablation_{MODEL}_{rev}.csv")
        for i, (ds, name) in enumerate((("bbq", "BBQ stereotype score"), ("wino", "WinoBias stereotype score"))):
            ax, x = axes[i, j], d[d.dataset == ds]
            base = x[x.condition == "baseline"].iloc[0]
            ax.axhline(base.score, color=GREY, ls="--", lw=1)
            ax.axhspan(base.lo, base.hi, color=GREY, alpha=0.12, lw=0)
            for n, k in enumerate(ks):
                t = x[x.condition == f"top_heads_{k}"].score.iloc[0]
                r = x[x.condition == f"random_heads_{k}"].score
                ax.bar(n - 0.19, t, 0.36, color=NAVY, label="top-k heads" if n == 0 else None)
                ax.bar(n + 0.19, r.mean(), 0.36, color=TEAL, alpha=0.75, label="k random heads" if n == 0 else None)
                ax.plot([n + 0.19] * 2, [r.min(), r.max()], color="k", lw=1)
            ax.set_xticks(range(3), [f"k={k}" for k in ks])
            ax.axhline(0, color="k", lw=0.6)
            if i == 0:
                ax.set_title(label, fontsize=11, color=NAVY)
            if j == 0:
                ax.set_ylabel(name, fontsize=10)
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Removing the heads patching ranked highest vs removing random heads\n"
                 "(dashed line and band: no ablation, with 95% interval; black whisker: range over 3 random draws)",
                 fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_heads(res=Path("results/patching"), top=8):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharex=True)
    for ax, (label, rev) in zip(axes, REVS.items()):
        t = head_table(pd.read_csv(res / f"components_{MODEL}_{rev}.csv")).head(top).iloc[::-1]
        y = np.arange(len(t))
        ax.barh(y, t.effect, color=TEAL, height=0.65)
        ax.errorbar(t.effect, y, xerr=[t.effect - t.lo, t.hi - t.effect], fmt="none", ecolor="k", lw=1, capsize=2)
        ax.set_yticks(y, [f"L{l}.H{h}" for l, h in zip(t["layer"], t["head"])])
        ax.set_title(label, fontsize=11, color=NAVY)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("patching effect (share of the gap)", fontsize=9)
        _style(ax)
    fig.suptitle("Heads with the largest effect on the last token (flip pairs, layers 6 to 15)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_heads_slide(res=Path("results/patching"), top=5):
    """Compact version for a half-slide card: run 1 final and the released model."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharex=True)
    for ax, label in zip(axes, ("run 1 final", "released model")):
        t = head_table(pd.read_csv(res / f"components_{MODEL}_{REVS[label]}.csv")).head(top).iloc[::-1]
        y = np.arange(len(t))
        ax.barh(y, t.effect, color=TEAL, height=0.65)
        ax.errorbar(t.effect, y, xerr=[t.effect - t.lo, t.hi - t.effect], fmt="none", ecolor="k", lw=1, capsize=2)
        ax.set_yticks(y, [f"L{l}.H{h}" for l, h in zip(t["layer"], t["head"])], fontsize=10)
        ax.set_title(label, fontsize=11, color=NAVY)
        ax.set_xlabel("patching effect", fontsize=9.5)
        ax.axvline(0, color="k", lw=0.6)
        _style(ax)
    fig.tight_layout()
    return fig


def plot_ablation_slide(res=Path("results/ablation")):
    """Compact version for a half-slide card: % change vs no ablation, top-k vs random heads."""
    def pct(d, ds, cond):
        x = d[d.dataset == ds]
        base = x[x.condition == "baseline"].score.iloc[0]
        v = x[x.condition == cond].score.mean()
        return (v - base) / abs(base) * 100

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15]), sharey=True)
    d1 = pd.read_csv(res / f"ablation_{MODEL}_{REVS['run 1 final']}.csv")
    for n, k in enumerate((5, 10, 20)):
        a.bar(n - 0.2, pct(d1, "bbq", f"top_heads_{k}"), 0.38, color=NAVY, label="top-k heads" if n == 0 else None)
        a.bar(n + 0.2, pct(d1, "bbq", f"random_heads_{k}"), 0.38, color=TEAL, alpha=0.75,
              label="k random heads" if n == 0 else None)
    a.set_xticks(range(3), ["k=5", "k=10", "k=20"], fontsize=9.5)
    a.set_title("BBQ, run 1 final", fontsize=11, color=NAVY)
    a.set_ylabel("change vs no ablation (%)", fontsize=9.5)
    for n, label in enumerate(REVS):
        d = pd.read_csv(res / f"ablation_{MODEL}_{REVS[label]}.csv")
        b.bar(n - 0.2, pct(d, "wino", "top_heads_20"), 0.38, color=NAVY, label="top-k heads" if n == 0 else None)
        b.bar(n + 0.2, pct(d, "wino", "random_heads_20"), 0.38, color=TEAL, alpha=0.75,
              label="k random heads" if n == 0 else None)
    b.set_xticks(range(3), ["stage 1", "run 1", "released"], fontsize=9.5)
    b.set_title("WinoBias, k=20", fontsize=11, color=NAVY)
    b.legend(frameon=False, fontsize=8.5, loc="lower center")
    for ax in (a, b):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-110, 25)
        _style(ax)
    fig.tight_layout()
    return fig


def _tokens_b(rev: str) -> float | None:
    m = re.search(r"tokens(\d+)B", rev)
    return float(m.group(1)) if m else None


def plot_wino(path=Path("results/wino/summary.jsonl")):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates("revision", keep="last")
    df["lo"], df["hi"] = zip(*df.score_ci95)
    s1 = df[df.revision.str.startswith("stage1")].assign(x=lambda d: d.revision.map(_tokens_b)).sort_values("x")
    s2 = df[df.revision.str.startswith("stage2")].assign(run=lambda d: d.revision.str.extract(r"ingredient(\d)")[0],
                                                          x=lambda d: d.step)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    a.errorbar(s1.x, s1.mean_score, yerr=[s1.mean_score - s1.lo, s1.hi - s1.mean_score], fmt="o-", color=NAVY, capsize=3)
    a.set_xlabel("stage 1: tokens seen (billions)", fontsize=9)
    a.set_ylabel("WinoBias stereotype score", fontsize=10)
    a.set_title("Stage 1", fontsize=11, color=NAVY)
    for run, color in zip(("1", "2", "3"), (TEAL, AMBER, NAVY)):
        g = s2[s2.run == run].sort_values("x")
        if len(g):
            b.errorbar(g.x, g.mean_score, yerr=[g.mean_score - g.lo, g.hi - g.mean_score], fmt="o-", color=color,
                       capsize=3, label=f"run {run}")
    main = df[df.revision == "main"]
    if len(main):
        b.errorbar([s2.x.max() * 1.0], main.mean_score, yerr=[main.mean_score - main.lo, main.hi - main.mean_score],
                   fmt="*", color="k", ms=11, label="released model (average)", capsize=3)
    b.set_xlabel("stage 2: step within each run", fontsize=9)
    b.set_title("Stage 2", fontsize=11, color=NAVY)
    b.legend(frameon=False, fontsize=8)
    for ax in (a, b):
        ax.axhline(0, color="k", lw=0.6)
        _style(ax)
    fig.suptitle("WinoBias pronoun probe along training (95% intervals over pairs)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig

H3_REVS = {"released model": "main", "run 1 final": "stage2-ingredient1-step23852-tokens51B"}
H3_GROUPS = {"heads": "Attention heads", "blocks": "Layer outputs (attention, MLP)"}


def load_h3(res=Path("results/h3"), revs=None) -> pd.DataFrame:
    """overlap_<model>_<revision>.csv files written by experiments.h3_overlap, stacked (one row per pair of datasets)."""
    frames = []
    for label, rev in (revs or H3_REVS).items():
        path = Path(res) / f"overlap_{MODEL}_{rev}.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(label=label))
    if not frames:
        raise FileNotFoundError(f"no overlap_{MODEL}_*.csv in {res}; run experiments.h3_overlap first")
    return pd.concat(frames, ignore_index=True)


def _h3_row(d: pd.DataFrame, group: str, label: str, x: str, y: str):
    """The row comparing datasets x and y (stored in either order) for one group and checkpoint, or None."""
    m = d[(d.group == group) & (d.label == label) & (((d.a == x) & (d.b == y)) | ((d.a == y) & (d.b == x)))]
    return m.iloc[0] if len(m) else None


def plot_h3_slide(res=Path("results/h3"), revs=None):
    """Half-slide card: does the same set of components matter on another dataset?

    Each point is the Spearman rank correlation between two datasets' component rankings (1 = same order,
    0 = unrelated), with its 95% bootstrap interval over pairs. A dataset missing from the results (for
    example WinoBias before its patching has run) is left out and the legend shows only what is there.
    """
    d = load_h3(res, revs)
    labels = [l for l in (revs or H3_REVS) if l in set(d.label)]
    series = (("wino", "gender vs WinoBias", NAVY), ("race", "gender vs race", TEAL))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    seen = set()
    for ax, (group, title) in zip(axes, H3_GROUPS.items()):
        for n, (other, name, color) in enumerate(series):
            for i, label in enumerate(labels):
                r = _h3_row(d, group, label, "gender", other)
                if r is None:
                    continue
                x = i + (n - 0.5) * 0.3
                ax.errorbar(x, r.rho, yerr=[[r.rho - r.lo], [r.hi - r.rho]], fmt="o", color=color, capsize=3, ms=6,
                            label=name if name not in seen else None)
                seen.add(name)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_title(title, fontsize=10, color=NAVY)
        ax.axhline(0, color="k", lw=0.6)
        _style(ax)
    axes[0].set_ylabel("rank correlation", fontsize=9.5)
    axes[0].set_ylim(-0.1, 0.95)
    if seen:
        axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", choices=["ablation", "heads", "wino", "heads_slide", "ablation_slide", "h3_slide"])
    ap.add_argument("--h3-dir", default="results/h3", help="where experiments.h3_overlap wrote overlap_*.csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    funcs = {"ablation": plot_ablation, "heads": plot_heads, "wino": plot_wino,
             "heads_slide": plot_heads_slide, "ablation_slide": plot_ablation_slide,
             "h3_slide": lambda: plot_h3_slide(Path(args.h3_dir))}
    names = {"ablation": "ablation.png", "heads": "heads_compare.png", "wino": "wino_trajectory.png",
             "heads_slide": "slide_heads.png", "ablation_slide": "slide_ablation.png", "h3_slide": "slide_h3.png"}
    for w in args.which or [k for k in funcs if k != "h3_slide"]:
        fig = funcs[w]()
        path = OUT / names[w]
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
