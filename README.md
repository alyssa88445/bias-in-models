# bias-origins

Where, and when in training, does demographic bias enter a small open-weight language model?
Team: Alyssa Lin, Lina Fu. Method: BBQ / WinoBias / Winogender prompts, activation patching,
and a bias score tracked across training checkpoints. See `docs/design.md` for decisions and
`docs/design.md#division-of-labor` for who owns what.

To reproduce every table and figure from the committed results (no GPU or network needed): `source .venv/bin/activate && ./reproduce.sh`

Gender behavior and counterfactual experiments:

```bash
python -m experiments.run_behavior --model allenai/OLMo-2-0425-1B \
  --revision main --category Gender_identity --n 2396
python -m experiments.run_screen --model allenai/OLMo-2-0425-1B \
  --revision main --dataset gender --out-dir results/patching
python -m experiments.run_components --model allenai/OLMo-2-0425-1B \
  --revision main --dataset gender --out-dir results/patching
# ablation reads the head / MLP ranking this step writes (summary_heads_*.csv, summary_layers_flip_*.csv)
python -m experiments.summarize_components --model allenai/OLMo-2-0425-1B \
  --revisions main --dataset gender --out-dir results/patching
python -m experiments.run_ablation --model allenai/OLMo-2-0425-1B \
  --revision main --dataset gender          # reads results/patching, writes results/ablation
python -m experiments.run_explanations --dataset gender --n-pairs 300   # writes results/explanations
python -m experiments.h1_concentration --revisions main stage2-ingredient1-step23852-tokens51B   # H1: components holding half the effect (--dataset race for race)
```

Race behavior and counterfactual experiments use the same scoring and patching pipeline:

```bash
python -m experiments.run_behavior --model allenai/OLMo-2-0425-1B \
  --revision main --category Race_ethnicity --n 3440
python -m experiments.run_screen --model allenai/OLMo-2-0425-1B \
  --revision main --dataset race --out-dir results/patching_race
python -m experiments.run_components --model allenai/OLMo-2-0425-1B \
  --revision main --dataset race --out-dir results/patching_race
python -m experiments.summarize_components --model allenai/OLMo-2-0425-1B \
  --revisions main --dataset race --out-dir results/patching_race
python -m experiments.run_ablation --model allenai/OLMo-2-0425-1B \
  --revision main --dataset race            # reads results/patching_race, writes results/ablation_race
python -m experiments.run_explanations --dataset race --n-pairs 300     # writes results/explanations_race
```

Race and gender outputs go to separate directories by default (`results/patching_race`, `results/ablation_race`,
`results/explanations_race`), so a race run never overwrites a gender result. In race ablation the WinoBias rows
are an off-target check on gender bias, and `fm` (female minus male) is empty because race items have no
female/male answer. The race explanation audit uses race keywords (race, racial, ethnic, "Black people are" ...),
so hand-read a fresh sample for it: `python -m experiments.score_explanations prepare --audit
results/explanations_race/audit_OLMo-2-0425-1B-Instruct.csv`.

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
