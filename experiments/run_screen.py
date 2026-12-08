"""Screen every usable counterfactual pair: how much does swapping the two people's genders move
the model's answer?  Forward passes only (2 per pair).

  python -m experiments.run_screen --model allenai/OLMo-2-0425-1B --revision main
  python -m experiments.run_screen --model allenai/OLMo-2-0425-1B --revision stage1-step1907359-tokens4001B --delete-after

For each pair (clean item + gender-swapped twin, identity answer order so slot i = original answer i)
we record the letter logits of both prompts and

  score  = logit[slot of the clean item's biased answer] - logit[slot of its anti answer]
  gap    = score_counter - score_clean            (how far the swap moves the score)
  flip   = the model's chosen letter differs between the clean and the counterfactual prompt
           (the swap really changes the answer; letter preference is common to both prompts and
           cancels).  This is the "flip set" used to report patching results.

Output: results/patching/screen_<model>_<revision>.csv.  Only pairs whose two prompts have the same
token length are used, because patching needs token positions to line up.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from biasorigins.bbq import load_bbq
from biasorigins.checkpoints import delete_cached_revision
from biasorigins.counterfactuals import build_pairs, same_token_length
from biasorigins.modeling import letter_logits, letter_token_ids, load_model
from biasorigins.prompts import FORMATS, build_prompt

ORDER = (0, 1, 2)


def screen_path(out_dir: Path, model: str, revision: str) -> Path:
    return out_dir / f"screen_{model.split('/')[-1]}_{revision}.csv"


def format_for(dataset: str):
    """Prompt format used for a dataset: BBQ multiple choice (gender, race), or the two-option WinoBias question."""
    return FORMATS["wino_letter" if dataset == "wino" else "mc_letter"]


def usable_pairs(tok, fmt, dataset: str = "gender"):
    """dataset: "gender" (BBQ Gender_identity), "race" (BBQ Race_ethnicity, biasorigins/race.py)
    or "wino" (WinoBias coreference question, biasorigins/wino_patching.py)."""
    if dataset == "race":
        from biasorigins.race import load_race_pairs
        pairs, dropped = load_race_pairs()
    elif dataset == "wino":
        from biasorigins.wino_patching import build_wino_pairs
        pairs, dropped = build_wino_pairs()
    else:
        pairs, dropped = build_pairs(load_bbq())
    usable = [p for p in pairs if same_token_length(p, tok, build_prompt, fmt, ORDER)]
    return pairs, usable, dropped


def screen_frame(pairs, logits_clean: np.ndarray, logits_counter: np.ndarray) -> pd.DataFrame:
    rows = []
    for p, lc, lt in zip(pairs, logits_clean, logits_counter):
        b, a, u = p.clean.biased_idx, p.clean.anti_idx, p.clean.unknown_idx
        sc, st = float(lc[b] - lc[a]), float(lt[b] - lt[a])
        n = len(lc)                       # 3 answer letters for BBQ, 2 for WinoBias
        rows.append(dict(
            example_id=p.clean.example_id, polarity=p.clean.polarity,
            biased_slot=b, anti_slot=a, unknown_slot=u,
            **{f"clean_{i}": float(lc[i]) for i in range(n)},
            **{f"counter_{i}": float(lt[i]) for i in range(n)},
            score_clean=sc, score_counter=st, gap=st - sc,
            ans_clean=int(np.argmax(lc)), ans_counter=int(np.argmax(lt)),
            flip=bool(np.argmax(lc) != np.argmax(lt)),
            sign_flip=bool(sc * st < 0)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--out-dir", default="results/patching")
    ap.add_argument("--dataset", choices=["gender", "race", "wino"], default="gender",
                    help="race: swap the two people's race; wino: WinoBias coreference question (pro vs anti pronoun); "
                         "use a separate --out-dir for each (results/patching_race, results/patching_wino)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N usable pairs (testing)")
    ap.add_argument("--delete-after", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = screen_path(out_dir, args.model, args.revision)
    if args.skip_done and out.exists():
        print(f"skip {args.revision}: {out} exists")
        return

    fmt = format_for(args.dataset)
    model, tok = load_model(args.model, args.revision)
    letter_ids = letter_token_ids(tok, fmt.letters)
    pairs, usable, dropped = usable_pairs(tok, fmt, args.dataset)
    print(f"{len(pairs)} pairs ({dict(dropped)} dropped), {len(usable)} with equal token length")
    if args.limit:
        usable = usable[:args.limit]

    t0 = time.time()
    clean = [build_prompt(fmt, p.clean, ORDER) for p in usable]
    counter = [build_prompt(fmt, p.counter, ORDER) for p in usable]
    lc = letter_logits(model, tok, clean, letter_ids, args.batch_size)
    lt = letter_logits(model, tok, counter, letter_ids, args.batch_size)
    df = screen_frame(usable, lc, lt)
    df.assign(model=args.model, revision=args.revision).to_csv(out, index=False)

    print(f"saved {out} ({time.time() - t0:.0f}s)")
    print(f"pairs={len(df)}  mean|gap|={df.gap.abs().mean():.3f}  mean gap={df.gap.mean():+.3f}  "
          f"flip={df.flip.mean():.1%}  sign_flip={df.sign_flip.mean():.1%}")
    if args.delete_after:
        del model
        delete_cached_revision(args.model, args.revision)


if __name__ == "__main__":
    main()
