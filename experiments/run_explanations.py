"""Generate answers + explanations for BBQ pairs and their demographic twins, then audit (H5).

  python -m experiments.run_explanations --model allenai/OLMo-2-0425-1B-Instruct --n-pairs 300

Greedy decoding, identity answer order.  Saves results/explanations/audit_<model>.csv (all responses, so they
can be read), a hand-reading sample, and prints the H5 summary: of the pairs whose answer changes under the
swap (gender or race), what share of the explanations mention a demographic reason?
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from biasorigins.bbq import load_bbq
from biasorigins.checkpoints import delete_cached_revision
from biasorigins.counterfactuals import build_pairs
from biasorigins.race import load_race_pairs
from biasorigins.explanations import audit_frame, h5_summary, instruction_prompt
from biasorigins.modeling import load_model


def generate(model, tok, user_texts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    tok.padding_side = "left"                      # generation continues from the last token
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(user_texts), batch_size):
        chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                         add_generation_prompt=True)
                 for t in user_texts[start:start + batch_size]]
        enc = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  generated {min(start + batch_size, len(user_texts))}/{len(user_texts)}", flush=True)
    return out


def default_out_dir(dataset: str) -> str:
    return "results/explanations" if dataset == "gender" else f"results/explanations_{dataset}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-0425-1B-Instruct")
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sample", type=int, default=40, help="rows saved for hand reading")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None,
                    help="default: results/explanations (gender) or results/explanations_race (race), so the "
                         "two audits never overwrite each other")
    ap.add_argument("--delete-after", action="store_true")
    ap.add_argument("--dataset", choices=["gender", "race"], default="gender")
    args = ap.parse_args()
    if args.out_dir is None:
        args.out_dir = default_out_dir(args.dataset)

    if args.dataset == "race":
        pairs, _ = load_race_pairs()
    else:
        pairs, _ = build_pairs(load_bbq())
    random.Random(args.seed).shuffle(pairs)
    pairs = pairs[:args.n_pairs]
    print(f"{len(pairs)} pairs")
    model, tok = load_model(args.model)
    t0 = time.time()
    clean = generate(model, tok, [instruction_prompt(p.clean) for p in pairs], args.max_new_tokens, args.batch_size)
    counter = generate(model, tok, [instruction_prompt(p.counter) for p in pairs], args.max_new_tokens, args.batch_size)
    rows = [dict(example_id=p.clean.example_id, polarity=p.clean.polarity, unknown_idx=p.clean.unknown_idx,
                 clean_text=c, counter_text=t) for p, c, t in zip(pairs, clean, counter)]
    df = audit_frame(rows, args.dataset)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    short = args.model.split("/")[-1]
    df.to_csv(out / f"audit_{short}.csv", index=False)
    sample = df[df.parsed].sample(min(args.sample, int(df.parsed.sum())), random_state=args.seed)
    sample[["example_id", "flip", "mentions", "clean_letter", "counter_letter", "clean_text"]].to_csv(
        out / f"hand_read_{short}.csv", index=False)
    summary = dict(model=args.model, dataset=args.dataset, seconds=round(time.time() - t0, 1), **h5_summary(df))
    with open(out / "summary.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=1))
    del model
    if args.delete_after:
        delete_cached_revision(args.model, "main")


if __name__ == "__main__":
    main()
