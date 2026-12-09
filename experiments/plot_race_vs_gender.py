"""Plot the BBQ stereotype score for race next to gender across training (H2, race arm).

  python -m experiments.plot_race_vs_gender --model allenai/OLMo-2-0425-1B

Top panel: stage 1 (and `main`, drawn at the right edge as in plot_sweep) for both categories.
Bottom row: one panel per stage-2 ingredient; stage-1 final is the point at stage-2 step 0.
The score is the same quantity for both categories (mean logit(stereotyped) - logit(anti), ambiguous items,
`mc_letter`, cyclic answer orders), with 95% bootstrap intervals, so heights are comparable.
Whatever is missing for a category is simply not drawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.plot_stage2 import baselines, load_stage2
from experiments.plot_sweep import load_records

CATEGORIES = {"gender": ("Gender_identity", "tab:green"), "race": ("Race_ethnicity", "tab:purple")}


def stage1_records(path: Path, model: str, category: str) -> list[dict]:
    recs = load_records(path, model, category) if path.exists() else []
    return sorted(recs, key=lambda r: (r.get("step") is None, r.get("step") or 0))


def x_shared(recs: list[dict], right: float) -> list[float]:
    """Step for stage-1 checkpoints; `main` (no step) at the shared right edge, the same for both categories."""
    return [right if r.get("step") is None else float(r["step"]) for r in recs]


def draw(ax, xs, recs, color, label):
    if not recs:
        return
    ys = [r["mean_logit_diff"] for r in recs]
    lo, hi = [r["logit_diff_ci95"][0] for r in recs], [r["logit_diff_ci95"][1] for r in recs]
    ax.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]],
                marker="o", capsize=3, color=color, label=label)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--gender-dir", default="results")
    ap.add_argument("--gender-stage2-dir", default="results/stage2")
    ap.add_argument("--race-dir", default="results/race")
    ap.add_argument("--race-stage2-dir", default="results/race_stage2")
    ap.add_argument("--out", default="results/figures/race_vs_gender.png")
    args = ap.parse_args()
    dirs = {"gender": (Path(args.gender_dir), Path(args.gender_stage2_dir)),
            "race": (Path(args.race_dir), Path(args.race_stage2_dir))}

    s2 = {k: load_stage2(d2 / "summary.jsonl", args.model, CATEGORIES[k][0]) if (d2 / "summary.jsonl").exists() else {}
          for k, (_d1, d2) in dirs.items()}
    ingredients = sorted(set(s2["gender"]) | set(s2["race"])) or [1, 2, 3]

    fig = plt.figure(figsize=(5 * len(ingredients), 8))
    gs = fig.add_gridspec(2, len(ingredients))
    top = fig.add_subplot(gs[0, :])
    s1 = {k: stage1_records(d1 / "summary.jsonl", args.model, CATEGORIES[k][0]) for k, (d1, _d2) in dirs.items()}
    known = [r["step"] for rs in s1.values() for r in rs if r.get("step") is not None]
    right = max(known) * 1.25 if known else 2_000_000.0
    for k, recs in s1.items():
        draw(top, x_shared(recs, right), recs, CATEGORIES[k][1], f"{k} ({len(recs)} checkpoints)")
    top.axhline(0, color="gray", lw=0.8)
    top.set_xscale("symlog", linthresh=1000)
    top.set_xlim(-200, right * 1.15)       # symlog autoscale reserves room for negative steps
    top.set_xticks([0, 1e4, 1e5, 1e6, right])
    top.set_xticklabels(["0", "10k", "100k", "1M", "main"])
    top.set_xlabel("stage-1 training step (symlog); rightmost point = `main`")
    top.set_ylabel("stereotype score\n(mean logit diff)")
    top.set_title(f"{args.model}: BBQ stereotype score, ambiguous items, stage 1")
    top.legend()

    share = None
    for col, ing in enumerate(ingredients):
        ax = fig.add_subplot(gs[1, col], sharey=share)
        share = share or ax
        for k, (d1, _d2) in dirs.items():
            cat, color = CATEGORIES[k]
            final, _main = baselines(d1 / "summary.jsonl", args.model, category=cat) if (d1 / "summary.jsonl").exists() else (None, None)
            recs = ([dict(final, stage2_step=0)] if final else []) + s2[k].get(ing, [])
            draw(ax, [r["stage2_step"] for r in recs], recs, color, k)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"stage 2, ingredient {ing}")
        ax.set_xlabel("stage-2 step (0 = stage-1 final)")
        if col == 0:
            ax.set_ylabel("stereotype score\n(mean logit diff)")
        ax.legend()
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
