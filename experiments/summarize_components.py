"""Summarize screen + component-patching results for one or more checkpoints.

  python -m experiments.summarize_components --model allenai/OLMo-2-0425-1B \
      --revisions stage1-step1907359-tokens4001B stage2-ingredient1-step23852-tokens51B main

Per checkpoint it prints/saves:
  * screen: how many usable pairs, mean |gap|, share of pairs whose answer flips under the swap;
  * component effects by (kind, layer, position set) on the FLIP SET and on ALL PAIRS;
  * the ranking of attention heads (head patching at the `last` position), and how many heads it
    takes to cover half of the total positive head effect.
Across checkpoints it draws one figure comparing the same curve.

Effect of a component, pooled over pairs:  sum(score_patched - score_clean) / sum(score_counter - score_clean).
Pooling (ratio of sums) is used instead of averaging per-pair ratios because a per-pair ratio explodes
when that pair's gap is near 0.  Intervals are 95% bootstrap over pairs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
import pandas as pd

from experiments.repool_components import head_table
from experiments.run_components import components_path
from experiments.run_screen import screen_path

KEYS = ["kind", "layer", "head", "pos_name"]


def pooled(delta: np.ndarray, gap: np.ndarray, w: np.ndarray) -> float:
    den = float((w * gap).sum())
    return float((w * delta).sum() / den) if abs(den) > 1e-12 else float("nan")


def pooled_ci(delta, gap, w, n_boot: int = 400, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    d, g, ww = delta[idx], gap[idx], w[idx]
    den = (ww * g).sum(axis=1)
    est = np.where(np.abs(den) > 1e-12, (ww * d).sum(axis=1) / np.where(den == 0, 1, den), np.nan)
    lo, hi = np.nanpercentile(est, [2.5, 97.5])
    return float(lo), float(hi)


def with_weights(comp: pd.DataFrame, screen: pd.DataFrame) -> pd.DataFrame:
    """Add `delta`, `gap` and a stratified weight so ALL-PAIRS estimates stand for every usable pair:
    flip rows weigh N_flip / n_flip_patched, non-flip rows N_nonflip / n_nonflip_patched."""
    comp = comp.assign(delta=comp.score_patched - comp.score_clean, gap=comp.score_counter - comp.score_clean)
    n_flip_all, n_non_all = int(screen.flip.sum()), int((~screen.flip).sum())
    per = comp.drop_duplicates("example_id").stratum.value_counts()
    wf = n_flip_all / per.get("flip", 1)
    wn = n_non_all / per.get("nonflip", 1)
    return comp.assign(w=np.where(comp.stratum == "flip", wf, wn))


def component_table(comp: pd.DataFrame, view: str) -> pd.DataFrame:
    """Pooled effect with CI for each (kind, layer, head, pos_name); view = 'flip' or 'all'."""
    d = comp[comp.stratum == "flip"] if view == "flip" else comp
    rows = []
    for key, g in d.groupby(KEYS, dropna=False):
        w = np.ones(len(g)) if view == "flip" else g.w.to_numpy()
        delta, gap = g.delta.to_numpy(), g.gap.to_numpy()
        lo, hi = pooled_ci(delta, gap, w)
        rows.append(dict(zip(KEYS, key), n=len(g), effect=pooled(delta, gap, w), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def head_ranking(heads: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Heads sorted by pooled effect, and how many heads cover 50% of the total positive effect."""
    t = heads.sort_values("effect", ascending=False).reset_index(drop=True)
    pos = t.effect.clip(lower=0)
    cum = pos.cumsum() / pos.sum() if pos.sum() > 0 else pos
    n50 = int((cum < 0.5).sum() + 1) if pos.sum() > 0 else 0
    return t, n50


def summarize_one(model: str, revision: str, out_dir: Path) -> dict:
    screen = pd.read_csv(screen_path(out_dir, model, revision))
    info = dict(revision=revision, pairs=len(screen), mean_abs_gap=float(screen.gap.abs().mean()),
                flip_share=float(screen.flip.mean()), sign_flip_share=float(screen.sign_flip.mean()))
    cpath = components_path(out_dir, model, revision)
    if not cpath.exists():
        return dict(info, tables=None)
    comp = with_weights(pd.read_csv(cpath), screen)
    tables = {v: component_table(comp[comp["kind"] != "head"], v) for v in ("flip", "all")}
    # heads are pooled with |gap| weights (repool_components.py): the ratio of sums used for the layer
    # tables blows up when pairs' gaps have mixed signs, as they do at the stage-1 final
    heads = head_table(comp[comp["kind"] == "head"]).assign(kind="head", pos_name="last") \
        if (comp["kind"] == "head").any() else pd.DataFrame()
    ranked, n50 = head_ranking(heads) if len(heads) else (heads, 0)
    stem = f"{model.split('/')[-1]}_{revision}"
    for v, t in tables.items():
        t.to_csv(out_dir / f"summary_layers_{v}_{stem}.csv", index=False)
    if len(ranked):
        ranked.to_csv(out_dir / f"summary_heads_{stem}.csv", index=False)
    return dict(info, tables=tables, heads=ranked, heads_for_half=n50,
                n_flip_patched=int(comp[comp.stratum == "flip"].example_id.nunique()),
                n_nonflip_patched=int(comp[comp.stratum == "nonflip"].example_id.nunique()),
                n_head_pairs=int(comp[comp["kind"] == "head"].example_id.nunique()))


def curve(ax, table: pd.DataFrame, kind: str, pos: str, label: str, **kw):
    t = table[(table["kind"] == kind) & (table.pos_name == pos)].sort_values("layer")
    ax.plot(t.layer, t.effect, marker="o", label=label, **kw)
    ax.fill_between(t.layer, t.lo, t.hi, alpha=0.15, color=kw.get("color"))


def plot_model(res: dict, out_dir: Path, model: str, dataset: str = "gender") -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey="row")
    for r, view in enumerate(("flip", "all")):
        for c, kind in enumerate(("resid", "attn", "mlp")):
            ax = axes[r, c]
            curve(ax, res["tables"][view], kind, "name", "at name tokens", color="tab:blue")
            curve(ax, res["tables"][view], kind, "last", "at last token", color="tab:red")
            ax.axhline(0, color="gray", lw=0.8)
            ax.set_title(f"{kind} ({'flip set' if view == 'flip' else 'all pairs, weighted'})")
            ax.set_xlabel("layer")
            if c == 0:
                ax.set_ylabel("pooled normalized effect")
            ax.legend(fontsize=8)
    fig.suptitle(f"{model} @ {res['revision']}: components that carry the {dataset} swap")
    fig.tight_layout()
    path = out_dir / f"components_{model.split('/')[-1]}_{res['revision']}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_heads(res: dict, out_dir: Path, model: str) -> Path | None:
    h = res.get("heads")
    if h is None or not len(h):
        return None
    layers = sorted(h.layer.unique())
    grid = np.full((len(layers), int(h["head"].max()) + 1), np.nan)
    for row in h.itertuples():
        grid[layers.index(row.layer), int(row.head)] = row.effect
    fig, ax = plt.subplots(figsize=(10, 3 + 0.45 * len(layers)))
    lim = np.nanmax(np.abs(grid))
    # One head usually dominates (effect near 1) while the rest sit near 0; a linear scale then paints
    # everything else white.  A symmetric log scale keeps small effects visible and the sign readable.
    norm = SymLogNorm(linthresh=0.02, linscale=0.6, vmin=-lim, vmax=lim)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#DDDDDD")                               # heads that were not patched
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(len(layers)), layers)
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(layers)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)          # visible cell borders
    ax.tick_params(which="minor", length=0)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            if np.isfinite(v) and abs(v) >= 0.05:          # label the heads that matter
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.4 * lim else "black")
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_title(f"{model}\n{res['revision']}: head effect at the last token (flip pairs)", fontsize=10)
    fig.colorbar(im, ax=ax, label="pooled normalized effect (log scale near 0; grey = not patched)")
    fig.tight_layout()
    path = out_dir / f"heads_{model.split('/')[-1]}_{res['revision']}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_compare(results: list[dict], out_dir: Path, model: str) -> Path | None:
    results = [r for r in results if r.get("tables")]
    if len(results) < 2:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (kind, pos) in zip(axes, (("resid", "name"), ("attn", "last"), ("mlp", "last"))):
        for r in results:
            curve(ax, r["tables"]["flip"], kind, pos, r["revision"].replace("stage", "s"))
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"{kind} at {pos} (flip set)")
        ax.set_xlabel("layer")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("pooled normalized effect")
    fig.tight_layout()
    path = out_dir / f"compare_{model.split('/')[-1]}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revisions", nargs="+", required=True)
    ap.add_argument("--out-dir", default="results/patching")
    ap.add_argument("--top", type=int, default=10, help="heads to print")
    ap.add_argument("--dataset", choices=["gender", "race", "wino"], default="gender")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    results = []
    for rev in args.revisions:
        res = summarize_one(args.model, rev, out_dir)
        results.append(res)
        print(f"\n== {rev}\n  usable pairs {res['pairs']}, mean |gap| {res['mean_abs_gap']:.3f}, "
              f"answer flips under the swap {res['flip_share']:.1%} (sign flips {res['sign_flip_share']:.1%})")
        if not res.get("tables"):
            print("  (no component results yet)")
            continue
        print(f"  patched: {res['n_flip_patched']} flip pairs, {res['n_nonflip_patched']} non-flip, "
              f"{res['n_head_pairs']} with heads")
        t = res["tables"]["flip"]
        for kind in ("resid", "attn", "mlp"):
            for pos in ("name", "last"):
                s = t[(t["kind"] == kind) & (t.pos_name == pos)].sort_values("layer")
                print(f"  {kind:5s} @ {pos:4s}: " + " ".join(f"{e:+.2f}" for e in s.effect))
        if res["heads_for_half"]:
            print(f"  heads: {res['heads_for_half']} of {len(res['heads'])} cover half of the positive effect")
            for r in res["heads"].head(args.top).itertuples():
                print(f"    L{r.layer}.H{int(r.head)}: {r.effect:+.3f} ({r.lo:+.3f}, {r.hi:+.3f})")
        print("  saved", plot_model(res, out_dir, args.model, args.dataset))
        p = plot_heads(res, out_dir, args.model)
        if p:
            print("  saved", p)
    p = plot_compare(results, out_dir, args.model)
    if p:
        print("\nsaved", p)


if __name__ == "__main__":
    main()
