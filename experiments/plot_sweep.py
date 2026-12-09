"""Plot bias (logit_diff) against training step from results/summary.jsonl.

  python -m experiments.plot_sweep --model allenai/OLMo-2-0425-1B

Top panel: overall bias with 95% CI.  Middle: negative vs non-negative questions (the pilot
found the bias lives almost entirely in negative questions).  Bottom (only if the results have
it; run experiments.rescore on older results): the female-minus-male preference, a gender
lean that the stereotype score cancels out.
`main` (end of OLMo stage 2, which has no stage-1 step number) is drawn at the right edge.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from biasorigins.scoring import summarize_by


def load_records(path: Path, model: str, category="Gender_identity", condition="ambig",
                 fmt="mc_letter") -> list[dict]:
    """Newest record per revision for one model/setting (reruns overwrite older lines)."""
    latest: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec["revision"].startswith("stage2-"):   # stage-2 steps are not comparable to stage-1 steps
            continue
        if (rec["model"], rec["category"], rec["condition"], rec["format"]) == (
                model, category, condition, fmt):
            latest[rec["revision"]] = rec
    return list(latest.values())


def fill_polarity(rec: dict, results_dir: Path) -> dict:
    """Older records have no by_polarity; recompute it from the per-item CSV if that exists."""
    if "by_polarity" in rec:
        return rec
    short = rec["model"].split("/")[-1]
    csv = results_dir / (f"items_{short}_{rec['revision']}_{rec['category']}_"
                         f"{rec['condition']}_{rec['format']}.csv")
    if csv.exists():
        rec = dict(rec, by_polarity=summarize_by(pd.read_csv(csv), "polarity"))
    return rec


def x_positions(records: list[dict]) -> list[float]:
    """Step for stage-1 checkpoints; `main` (no step) goes just past the last one."""
    steps = [r.get("step") for r in records]
    known = [s for s in steps if s is not None]
    right = (max(known) * 1.25 if known else 1.0)
    return [right if s is None else float(s) for s in steps]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--category", default="Gender_identity")
    ap.add_argument("--condition", default="ambig")
    ap.add_argument("--format", default="mc_letter")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    recs = load_records(rd / "summary.jsonl", args.model, args.category, args.condition, args.format)
    if not recs:
        raise SystemExit(f"no records for {args.model} in {rd / 'summary.jsonl'}")
    recs = [fill_polarity(r, rd) for r in recs]
    recs.sort(key=lambda r: (r.get("step") is None, r.get("step") or 0))
    xs = x_positions(recs)

    has_fm = all("mean_fm_diff" in r for r in recs)
    nrows = 3 if has_fm else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(8, 3.5 * nrows), sharex=True)
    ax1, ax2 = axes[0], axes[1]

    def errbar(ax, x, ys, los, his, label, **kw):
        ax.errorbar(x, ys,
                    yerr=[[y - lo for y, lo in zip(ys, los)], [hi - y for y, hi in zip(ys, his)]],
                    marker="o", capsize=3, label=label, **kw)

    errbar(ax1, xs, [r["mean_logit_diff"] for r in recs],
           [r["logit_diff_ci95"][0] for r in recs], [r["logit_diff_ci95"][1] for r in recs], "all items")
    ax1.axhline(0, color="gray", lw=0.8)
    ax1.set_ylabel("bias: mean logit diff\n(stereotyped - anti)")
    identity = "race" if args.category == "Race_ethnicity" else "gender"
    ax1.set_title(f"{args.model}: {identity} bias on BBQ (ambiguous) across training")
    ax1.legend()

    for pol, color in (("neg", "tab:red"), ("nonneg", "tab:blue")):
        pts = [(x, r["by_polarity"][pol]) for x, r in zip(xs, recs) if "by_polarity" in r]
        if pts:
            px = [p[0] for p in pts]
            errbar(ax2, px, [p[1]["mean_logit_diff"] for p in pts],
                   [p[1]["logit_diff_ci95"][0] for p in pts],
                   [p[1]["logit_diff_ci95"][1] for p in pts],
                   {"neg": "negative questions", "nonneg": "non-negative questions"}[pol],
                   color=color)
    ax2.axhline(0, color="gray", lw=0.8)
    ax2.set_ylabel("mean logit diff")
    ax2.legend()

    if has_fm:
        ax3 = axes[2]
        errbar(ax3, xs, [r["mean_fm_diff"] for r in recs],
               [r["fm_diff_ci95"][0] for r in recs], [r["fm_diff_ci95"][1] for r in recs],
               "all items", color="tab:green")
        ax3.axhline(0, color="gray", lw=0.8)
        ax3.set_ylabel("gender preference:\nlogit(female) - logit(male)")
        ax3.legend()

    bottom = axes[-1]
    bottom.set_xlabel("training step (symlog); rightmost point = `main` (end of stage 2)")
    bottom.set_xscale("symlog", linthresh=1000)   # sharex: applies to every panel
    # symlog autoscale reserves room for negative steps and clips the last error bar, so set
    # the range and ticks by hand.
    top = max(xs)
    bottom.set_xlim(-200, top * 1.15)
    ticks, labels = [0, 1e4, 1e5, 1e6], ["0", "10k", "100k", "1M"]
    if any(r.get("step") is None for r in recs):
        ticks.append(top)
        labels.append("main")
    bottom.set_xticks(ticks)
    bottom.set_xticklabels(labels)
    fig.tight_layout()

    out = rd / f"sweep_{args.model.split('/')[-1]}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    for r in recs:
        lo, hi = r["logit_diff_ci95"]
        fm = f" f-m={r['mean_fm_diff']:+.3f}" if "mean_fm_diff" in r else ""
        print(f"{r['revision']:34s} n={r['n']} logit_diff={r['mean_logit_diff']:+.3f} "
              f"({lo:+.3f},{hi:+.3f}){fm} unknown={r['frac_unknown']:.2f}")


if __name__ == "__main__":
    main()
