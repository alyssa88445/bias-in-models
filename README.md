# bias-origins

Where, and when in training, does demographic bias enter a small open-weight language model?
Team: Alyssa Lin, Lina Fu. Method: BBQ / WinoBias / Winogender prompts, activation patching,
and a bias score tracked across training checkpoints. See `docs/design.md` for decisions and
`docs/design.md#division-of-labor` for who owns what.

## Setup (each person, once)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

Re-run `source .venv/bin/activate` in every new terminal.
Pinned versions are in `requirements.txt` so both of you get identical numbers.

## Team rules

1. **One owner per module** (table in `docs/design.md`). Only the owner edits a file directly.
   To change someone else's file, open a PR and tag them.
2. **Never push to `main`.** Work on a branch (`alyssa/<topic>`, `lina/<topic>`), open a PR,
   and have the other person read it before merging. Merge only when `pytest` passes.
3. **Scripts and modules, not notebooks.** Notebooks produce unreadable merge conflicts.
   Explore in a notebook if you like, but move working code into `biasorigins/`.
4. **Interfaces are contracts.** `BBQItem` (bbq.py), the per-item results CSV columns
   (scoring.py `aggregate_items`), and `letter_logits` (modeling.py) are what the other
   person's code depends on. Changing them needs a heads-up first.
5. **Everything is seeded and logged.** Every run appends one line to `results/summary.jsonl`
   (model, revision, format, seed, metrics). That file is committed; per-item CSVs are not.
6. **Disk is small.** Use `--delete-after` on checkpoint sweeps. Each Pythia checkpoint is
   hundreds of MB to several GB.
