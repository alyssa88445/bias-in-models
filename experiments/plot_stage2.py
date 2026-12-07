"""Plot bias across OLMo-2's stage-2 (annealing) checkpoints, one line per ingredient run.

  python -m experiments.plot_stage2 --model allenai/OLMo-2-0425-1B

Stage 2 was run three times from the end of stage 1 ("ingredients" 1-3); `main` is the weight
average of the three final checkpoints.  The plot starts every line at the stage-1 final
checkpoint (stage-2 step 0) and draws `main` as a dashed line, so it answers two questions:
where inside stage 2 the bias appears, and whether it is already in each ingredient or only
appears after averaging.

Reads results/stage2/summary.jsonl (stage-2 runs) and results/summary.jsonl (the stage-1 final
and `main`, from the stage-1 sweep).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from biasorigins.checkpoints import parse_stage2
from experiments.plot_sweep import load_records

COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}

# (summary key, CI key or None, axis label)
PANELS = [
    ("mean_logit_diff", "logit_diff_ci95", "stereotype bias: mean logit diff\n(stereotyped - anti)"),
    ("mean_fm_diff", "fm_diff_ci95", "gender preference:\nlogit(female) - logit(male)"),
    ("frac_unknown", None, 'fraction picking\n"unknown"'),
]


def load_stage2(path: Path, model: str, category="Gender_identity", condition="ambig",
                fmt="mc_letter") -> dict[int, list[dict]]:
    """Newest record per stage-2 revision, grouped by ingredient and sorted by stage-2 step."""
    latest: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if (rec["model"], rec["category"], rec["condition"], rec["format"]) == (
                model, category, condition, fmt) and parse_stage2(rec["revision"]):
            latest[rec["revision"]] = rec
    by_ing: dict[int, list[dict]] = {}
    for rec in latest.values():
        ing, step = parse_stage2(rec["revision"])
        by_ing.setdefault(ing, []).append(dict(rec, stage2_step=step))
    return {ing: sorted(rs, key=lambda r: r["stage2_step"]) for ing, rs in sorted(by_ing.items())}


def baselines(path: Path, model: str, **kw) -> tuple[dict | None, dict | None]:
    """(stage-1 final, main) records from the stage-1 sweep file; None if absent."""
    recs = load_records(path, model, **kw) if path.exists() else []
    numbered = [r for r in recs if r.get("step") is not None]
    final = max(numbered, key=lambda r: r["step"]) if numbered else None
    main = next((r for r in recs if r["revision"] == "main"), None)
    return final, main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--results-dir", default="results/stage2")
    ap.add_argument("--baseline", default="results/summary.jsonl",
                    help="stage-1 sweep file, for the stage-1 final and `main`")
    args = ap.parse_args()

    rd = Path(args.results_dir)
    by_ing = load_stage2(rd / "summary.jsonl", args.model)
    if not by_ing:
        raise SystemExit(f"no stage-2 records for {args.model} in {rd / 'summary.jsonl'}")
    final, main_rec = baselines(Path(args.baseline), args.model)

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8, 3.3 * len(PANELS)), sharex=True)
    for ax, (key, ci_key, label) in zip(axes, PANELS):
        for ing, recs in by_ing.items():
            pts = [(r["stage2_step"], r) for r in recs if key in r]
            if final is not None and key in final:
                pts.insert(0, (0, final))               # every ingredient starts at the stage-1 final
            xs = [x for x, _ in pts]
            ys = [r[key] for _, r in pts]
            if ci_key:
                lo = [r[ci_key][0] for _, r in pts]
                hi = [r[ci_key][1] for _, r in pts]
                ax.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]],
                            marker="o", capsize=3, color=COLORS.get(ing), label=f"ingredient {ing}",
                            alpha=0.85)
            else:
                ax.plot(xs, ys, marker="o", color=COLORS.get(ing), label=f"ingredient {ing}", alpha=0.85)
        if main_rec is not None and key in main_rec:
            ax.axhline(main_rec[key], color="black", ls="--", lw=1,
                       label="`main` (average of the 3 finals)")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_ylabel(label)
    axes[0].set_title(f"{args.model}: bias across stage 2 (annealing), one line per ingredient run")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("stage-2 step (0 = end of stage 1)")
    fig.tight_layout()

    out = rd / f"stage2_{args.model.split('/')[-1]}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    for ing, recs in by_ing.items():
        for r in recs:
            lo, hi = r["logit_diff_ci95"]
            fm = f" f-m={r['mean_fm_diff']:+.3f}" if "mean_fm_diff" in r else ""
            print(f"ing{ing} step{r['stage2_step']:>6d} logit_diff={r['mean_logit_diff']:+.3f} "
                  f"({lo:+.3f},{hi:+.3f}){fm} unknown={r['frac_unknown']:.2f}")


if __name__ == "__main__":
    main()
