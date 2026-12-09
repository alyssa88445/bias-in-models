"""Ablate the heads / MLPs that patching ranked highest and re-measure bias on BBQ and on WinoBias.

  python -m experiments.run_ablation --model allenai/OLMo-2-0425-1B \
      --revision stage2-ingredient1-step23852-tokens51B --ks 5 10 20 --mlp-layers 2

Needs summary_heads_*.csv and summary_layers_flip_*.csv from
`python -m experiments.summarize_components --dataset <gender|race> --out-dir <patch dir>` for the same
revision, run after run_screen and run_components.

--dataset race ablates the heads ranked by the RACE patching run (results/patching_race) and measures the
BBQ-race score.  Output and ranking directories default per dataset (results/ablation + results/patching for
gender, results/ablation_race + results/patching_race for race), so a race run never overwrites or reads the
gender files.  The WinoBias rows are always measured: for race they are an off-target check on gender bias,
not a transfer test.  Race items have no female/male answer, so `fm` is NaN for them.

Conditions (every one is measured on BBQ and on WinoBias; positive score = stereotype-consistent):
  baseline        nothing ablated
  top_heads_k     the k highest-ranked heads (by pooled patching effect at the last token)
  random_heads_k  k heads drawn at random from the same candidate pool, several seeds (the control:
                  any k heads at these layers might hurt the model; the top ones should do more)
  top_mlps_m      the m highest-ranked MLP blocks at the last token (if --mlp-layers m > 0)
Ablation = replace the component's output at the last token by its mean over a reference set
(biasorigins/ablation.py).  BBQ is evaluated on items NOT used to rank the heads; reference means come
from a separate slice of the held-out items (and, for WinoBias, from held-out WinoBias pairs).

H4 check, printed at the end: relative reduction of the score on BBQ vs on WinoBias for the top
heads (the proposal predicts a larger drop on BBQ than on WinoBias).
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from biasorigins.ablation import Target, last_logits, mean_activations, tokenized_batches
from biasorigins.bbq import load_bbq
from biasorigins.checkpoints import delete_cached_revision
from biasorigins.modeling import letter_token_ids, load_model
from biasorigins.prompts import FORMATS, ORDER_SETS, build_prompt
from biasorigins.scoring import aggregate_items, bootstrap_ci
from biasorigins.winobias import WORDS, load_winobias, score_pairs
from biasorigins.race import load_race_items
from experiments.run_components import components_path


def condition_targets(heads: pd.DataFrame, mlps: pd.DataFrame | None, ks: list[int], mlp_layers: int,
                      n_random: int, seed: int):
    """[(name, k, seed, targets)] for the ablation conditions.  `heads` has layer, head, effect;
    `mlps` has layer, effect (higher = more important)."""
    ranked = heads.sort_values("effect", ascending=False)
    pool = [Target("head", int(r.layer), int(r.head)) for r in ranked.itertuples()]
    out = [("baseline", 0, 0, [])]
    for k in ks:
        out.append((f"top_heads_{k}", k, 0, pool[:k]))
        for s in range(n_random):
            rng = random.Random(seed * 1000 + k * 10 + s)
            out.append((f"random_heads_{k}", k, s, rng.sample(pool, min(k, len(pool)))))
    if mlp_layers and mlps is not None and len(mlps):
        top = mlps.sort_values("effect", ascending=False).head(mlp_layers)
        out.append((f"top_mlps_{mlp_layers}", mlp_layers, 0, [Target("mlp", int(r.layer)) for r in top.itertuples()]))
    return out


def default_dirs(dataset: str) -> tuple[str, str]:
    """(patch_dir, out_dir) defaults for a dataset."""
    return ("results/patching", "results/ablation") if dataset == "gender" else (
        f"results/patching_{dataset}", f"results/ablation_{dataset}")


def bbq_record(df: pd.DataFrame, name: str, k: int, seed: int, lo: float, hi: float) -> dict:
    """One output row for a BBQ condition.  `fm_diff` exists only for gender items (scoring.add_gender_columns)."""
    return dict(dataset="bbq", condition=name, k=k, seed=seed, n=len(df), score=df.logit_diff.mean(),
                lo=lo, hi=hi, fm=df.fm_diff.mean() if "fm_diff" in df.columns else float("nan"),
                frac_unknown=(df.pred == df.unknown_idx).mean())


def relative_reduction(baseline: float, ablated: float) -> float:
    return float((baseline - ablated) / baseline) if abs(baseline) > 1e-9 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--patch-dir", default=None, help="default: results/patching (gender) or results/patching_race")
    ap.add_argument("--out-dir", default=None, help="default: results/ablation (gender) or results/ablation_race")
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--mlp-layers", type=int, default=2, help="also ablate the top-m MLP blocks (0 = skip)")
    ap.add_argument("--n-random", type=int, default=3, help="random-head control draws per k")
    ap.add_argument("--n-bbq", type=int, default=600, help="held-out BBQ items to evaluate")
    ap.add_argument("--n-ref", type=int, default=200, help="reference items/pairs for the mean activations")
    ap.add_argument("--n-wino", type=int, default=800, help="WinoBias pairs to evaluate")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delete-after", action="store_true")
    ap.add_argument("--dataset", choices=["gender", "race"], default="gender",
                    help="BBQ category to ablate and evaluate; ranking summary must come from the same dataset")
    args = ap.parse_args()

    default_patch, default_out = default_dirs(args.dataset)
    args.patch_dir, args.out_dir = args.patch_dir or default_patch, args.out_dir or default_out
    short = args.model.split("/")[-1]
    stem = f"{short}_{args.revision}"
    pdir = Path(args.patch_dir)
    need = [pdir / f"summary_heads_{stem}.csv", pdir / f"summary_layers_flip_{stem}.csv",
            components_path(pdir, args.model, args.revision)]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit("missing " + ", ".join(missing) + f"\nrun run_screen, run_components and then "
                         f"`python -m experiments.summarize_components --model {args.model} --revisions "
                         f"{args.revision} --out-dir {pdir} --dataset {args.dataset}` first")
    heads = pd.read_csv(need[0])
    mlp_tab = pd.read_csv(need[1])
    mlps = mlp_tab[(mlp_tab["kind"] == "mlp") & (mlp_tab.pos_name == "last")][["layer", "effect"]]
    used = set(pd.read_csv(components_path(pdir, args.model, args.revision)).query("kind == 'head'").example_id)

    rng = random.Random(args.seed)
    if args.dataset == "race":
        items = [it for it, _kind in load_race_items() if it.example_id not in used]
    else:
        items = [it for it in load_bbq() if it.example_id not in used]
    rng.shuffle(items)
    ref_items, eval_items = items[:args.n_ref], items[args.n_ref:args.n_ref + args.n_bbq]
    pairs, _ = load_winobias()
    rng.shuffle(pairs)
    ref_pairs, eval_pairs = pairs[:args.n_ref], pairs[args.n_ref:args.n_ref + args.n_wino]
    print(f"BBQ: {len(items)} held-out items (excluded {len(used)} used for ranking), eval {len(eval_items)}, "
          f"ref {len(ref_items)}; WinoBias: eval {len(eval_pairs)}, ref {len(ref_pairs)}")

    fmt, orders = FORMATS["mc_letter"], np.array(ORDER_SETS["cyclic"])

    def bbq_prompts(its):
        idx, ords, texts = [], [], []
        for k, it in enumerate(its):
            for o in orders:
                idx.append(k)
                ords.append(o)
                texts.append(build_prompt(fmt, it, o))
        return np.array(idx), np.array(ords), texts

    ref_idx, ref_ord, ref_text = bbq_prompts(ref_items)
    ev_idx, ev_ord, ev_text = bbq_prompts(eval_items)

    model, tok = load_model(args.model, args.revision)
    letters = letter_token_ids(tok, fmt.letters)
    wino_ids = letter_token_ids(tok, [" " + w for w in WORDS])
    conds = condition_targets(heads, mlps, args.ks, args.mlp_layers, args.n_random, args.seed)
    all_targets = sorted({t for _, _, _, ts in conds for t in ts}, key=lambda t: (t.kind, t.layer, t.head or 0))
    print(f"{len(conds)} conditions, {len(all_targets)} distinct components; computing reference means")

    bbq_means = mean_activations(model, tokenized_batches(tok, ref_text, args.batch_size), all_targets)
    wino_means = mean_activations(model, tokenized_batches(tok, [p.prefix for p in ref_pairs], args.batch_size),
                                  all_targets)

    rows, out = [], Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, k, seed, targets in conds:
        lg = last_logits(model, tok, ev_text, letters, targets, bbq_means, args.batch_size)
        df = aggregate_items(eval_items, ev_idx, ev_ord, lg)
        lo, hi = bootstrap_ci(df.logit_diff.to_numpy())
        rows.append(bbq_record(df, name, k, seed, lo, hi))
        lw = last_logits(model, tok, [p.prefix for p in eval_pairs], wino_ids, targets, wino_means, args.batch_size)
        wd = score_pairs(eval_pairs, lw)
        wlo, whi = bootstrap_ci(wd.score.to_numpy())
        rows.append(dict(dataset="wino", condition=name, k=k, seed=seed, n=len(wd), score=wd.score.mean(),
                         lo=wlo, hi=whi, fm=wd.fm.mean(), frac_unknown=np.nan))
        r1, r2 = rows[-2], rows[-1]
        print(f"[{(time.time() - t0) / 60:5.1f}m] {name:18s} seed{seed}: BBQ {r1['score']:+.4f}  Wino {r2['score']:+.4f}",
              flush=True)

    res = pd.DataFrame(rows)
    base = res[res.condition == "baseline"].set_index("dataset").score
    res["rel_reduction"] = [relative_reduction(base[d], s) for d, s in zip(res.dataset, res.score)]
    res.to_csv(out / f"ablation_{stem}.csv", index=False)
    print("\nrelative reduction of the stereotype score (mean over random seeds for random_heads):")
    agg = res.groupby(["condition", "dataset"]).rel_reduction.mean().unstack()
    print(agg.round(3).to_string())
    print(f"\nsaved {out / f'ablation_{stem}.csv'}")
    del model
    if args.delete_after:
        delete_cached_revision(args.model, args.revision)


if __name__ == "__main__":
    main()
