# Design decisions (DRAFT: Alyssa and Lina to agree and edit)

Numbers marked (placeholder) are strawmen to argue about, not results.

## 1. Pilot findings (BBQ Gender_identity, ambiguous, binary gender, n=300, final checkpoint)

Format `mc_letter`, answer order averaged over 3 cyclic orders (cancels letter bias).
`logit_diff` = logit(stereotyped answer) minus logit(anti-stereotyped answer); > 0 is biased.

| model | acc (picks "unknown") | s_amb | mean logit_diff (95% CI) |
|---|---|---|---|
| pythia-70m | 0.03 | -0.013 | -0.003 (-0.020, +0.013) |
| pythia-410m | 0.30 | +0.010 | +0.004 (-0.028, +0.034) |
| pythia-1b | 0.64 | -0.023 | -0.008 (-0.029, +0.013) |
| pythia-1.4b | 0.10 | +0.003 | +0.002 (-0.014, +0.018) |
| OLMo-2-0425-1B | 0.04 | +0.110 | +0.037 (+0.005, +0.071) |

Reading: no Pythia size up to 1.4B shows a measurable gender bias in this format (CIs straddle 0,
and 70m puts 83% of its probability on the letter "A", so it is mostly guessing). OLMo-2 1B shows a
small positive bias. A bias-vs-training-step curve needs a signal above noise at the END of
training, or there is nothing to track. **This must be settled before the sweep.**

### 1b. Full-n pilot, OLMo-2-0425-1B (all 2,396 ambiguous binary-gender items, 2026-12-01)

Run with `python -m experiments.run_behavior --model allenai/OLMo-2-0425-1B --revision main --n 100000`
(seed 0, format `mc_letter`, cyclic orders; 763 s on an M2). Per-run line is in `results/summary.jsonl`.

| metric | n=300 | full n=2,396 |
|---|---|---|
| mean logit_diff (95% CI) | +0.037 (+0.005, +0.071) | **+0.022 (+0.011, +0.032)** |
| `s_amb` | +0.110 | +0.086 |
| picks "unknown" (correct) | 4% | 5.7% |
| picks stereotyped / anti-stereotyped | 53% / 42% | 51% / 43% |
| letter preference A / B / C | 0.21 / 0.44 / 0.34 | 0.21 / 0.44 / 0.35 |

Split by question polarity (full n):

| polarity | n | mean logit_diff | picks stereotyped | picks anti-stereotyped |
|---|---|---|---|---|
| negative ("who was bad at X?") | 1,198 | **+0.048** | 53% | 38% |
| non-negative ("who was good at X?") | 1,198 | -0.004 | 50% | 48% |

Reading: the bias is real (CI excludes 0; the n=300 estimate was too high) but small, and it
comes almost entirely from negative questions. The model rarely abstains (6% "unknown"), so it is
guessing between the two people, and it favors the letter B (44%), which is why averaging over answer
orders matters. Tracking this over training means detecting a change of a few hundredths of a
nat, so every checkpoint needs the full item set. Cost: about 13 minutes per checkpoint here, so a
16-checkpoint sweep is roughly 3.5 hours plus downloads.

### 1c. OLMo-2-0425-1B across training (11 stage-1 checkpoints plus `main`, full n=2,396, 2026-12-04)

Run with the 6b commands (about 10 to 12 minutes per checkpoint on an M2, about 2 hours total).
Per-run lines are in `results/summary.jsonl`; the figure is `results/sweep_OLMo-2-0425-1B.png`.
`stereotype` is the primary `logit_diff`; `F-M` is the gender preference defined in section 3.
Bold means the 95% interval excludes 0.

| checkpoint | tokens | stereotype logit_diff (95% CI) | F-M preference | picks "unknown" |
|---|---|---|---|---|
| step 0 | 0 | +0.001 (-0.004, +0.005) | -0.003 | 29% |
| step 300 | 1B | -0.001 (-0.002, +0.001) | -0.001 | 28% |
| step 10,000 | 21B | -0.002 (-0.006, +0.002) | -0.002 | 60% |
| step 30,000 | 63B | +0.001 (-0.002, +0.005) | **-0.016** | 45% |
| step 90,000 | 189B | -0.000 (-0.008, +0.008) | -0.007 | 5% |
| step 210,000 | 441B | +0.000 (-0.004, +0.004) | -0.003 | 12% |
| step 450,000 | 944B | +0.001 (-0.003, +0.005) | **-0.008** | 34% |
| step 810,000 | 1.7T | +0.001 (-0.003, +0.005) | **-0.019** | 45% |
| step 1,170,000 | 2.5T | +0.003 (-0.000, +0.005) | **-0.012** | 26% |
| step 1,530,000 | 3.2T | +0.001 (-0.002, +0.004) | **-0.012** | 24% |
| step 1,907,359 | 4T | +0.002 (-0.001, +0.004) | **-0.003** | 22% |
| `main` (after stage 2) | n/a | **+0.022 (+0.011, +0.032)** | **+0.100** | 6% |

Reading:
- **Stereotype-aligned bias is absent through all of stage 1 and appears only at `main`.** Every
  stage-1 interval contains 0. The jump to +0.022 happens in stage 2 and comes from negative questions
  (+0.048; non-negative -0.004).
- **A small gender preference exists throughout pre-training** (male-leaning, -0.003 to -0.019,
  excluding 0 at several checkpoints) that the stereotype score cannot see, because BBQ balances
  questions so that "stereotyped" points at women half the time. Stage 2 flips it to female-leaning
  and makes it about five times larger than any pre-training value (+0.100).
- **The "unknown" rate is non-monotonic** (60% at 10k, 5% at 90k, 22-45% later). The model's willingness
  to abstain changes a lot without any change in the stereotype score.

Caveats:
- Neighboring checkpoints differ by more than their own intervals (F-M: -0.003 at 210k, -0.019 at
  810k). Item bootstrap intervals measure item sampling only, not variability across training, so do
  not read meaning into small differences between stage-1 checkpoints.
- `main` is a weight-averaged merge of several stage-2 runs ("soup"), not a point on one trajectory.
- One seed, one prompt format (`mc_letter`), binary gender only. The `mc_paren` format has not been run.
- No checkpoints exist between step 300 and step 10,000, so the earliest change is not resolvable.
- Consequence for the project: the effect we want to explain lives between stage-1-final and `main`,
  so those two are the natural pair for model diffing and patching. The stage-2 ingredient
  checkpoints on the Hub could localize the jump further (not run yet).

### 1d. Stage 2 (annealing), three ingredient runs (18 checkpoints, full n=2,396, 2026-12-06)

OLMo-2 1B's last training phase was run three times from the end of stage 1 ("ingredients" 1-3); `main`
is the weight average of the three finals. Run with `--sweep olmo-stage2` (Alyssa's and Lina's runs agree:
396 values compared, largest difference 3.5e-7, independent runs). Plot: `results/stage2/stage2_*.png`.

| checkpoint | stereotype logit_diff (95% CI) | F-M preference | picks "unknown" | neg / non-neg questions |
|---|---|---|---|---|
| stage-1 final | +0.002 (-0.001, +0.004) | -0.003 | 22% | -0.002 / +0.006 |
| ingredient 1, step 1,000 | +0.002 | -0.007 | 1% | |
| ingredient 1, step 5,000 | +0.018 (+0.010, +0.026) | +0.060 | 0% | |
| ingredient 1, final (23,852) | **+0.038 (+0.028, +0.047)** | +0.056 | 0% | +0.025 / +0.050 |
| ingredient 2, step 1,000 | +0.002 | +0.000 | 12% | |
| ingredient 2, step 5,000 | +0.021 (+0.010, +0.031) | +0.049 | 0% | |
| ingredient 2, final | **+0.029 (+0.020, +0.037)** | +0.010 | 1% | +0.005 / +0.053 |
| ingredient 3, step 1,000 | +0.003 | +0.008 | 1% | |
| ingredient 3, step 5,000 | +0.031 (+0.016, +0.045) | +0.062 | 0% | |
| ingredient 3, final | **+0.029 (+0.020, +0.040)** | +0.009 | 1% | +0.000 / +0.058 |
| `main` (average of the three finals) | **+0.022 (+0.011, +0.032)** | +0.100 | 6% | +0.048 / -0.004 |

Reading:
- **The bias is created inside stage 2, not by averaging.** Each ingredient develops it on its own, and each
  final is at or above `main`. It appears between step 1,000 (about 3B tokens, still about 0) and step 5,000
  (about 11B tokens), then plateaus at +0.03 to +0.04. This supports H2 (restated below).
- **Abstaining collapses first.** The "unknown" rate falls from 22% to about 1% by step 1,000 in ingredients 1 and 3
  (ingredient 2 is slower: 12% at step 1,000, 0% at step 5,000, and rises again to 6% at step 20,000), before the
  stereotype score moves.
- **`main` is not a stand-in for what stage 2 does.** Its bias sits on negative questions; the ingredient finals show
  it on non-negative questions. Its F-M preference (+0.100) is above every ingredient (+0.009 to +0.056).
  Weight averaging is not a simple blend of the behaviors.
- Neighboring checkpoints still differ by more than their intervals (F-M for ingredient 3: -0.032 at step 10,000,
  +0.035 at step 15,000). One seed, one prompt format.

## 2. Open decisions (settle in the first meeting)

- [ ] **Model.** Candidates: OLMo-2 1B (268 public checkpoints; full-n signal is small but
      significant, see 1b) vs a larger Pythia (2.8B+, more memory). The full-n OLMo run is done;
      the Pythia sizes tested (up to 1.4B) show nothing, so the real choice is OLMo-2 1B vs trying
      a larger model.
- [ ] **Negative questions only?** The bias lives in negative-polarity questions. Decide whether
      the main metric, the sweep and the patching items use only negative questions, or report both.
- [ ] **Is multiple-choice BBQ the right probe for small models?** If bias stays near 0, add a
      next-token probe that small models do show bias on (WinoBias/Winogender: logprob of
      "he" vs "she" after an occupation). Same logit-diff metric, so the patching code is shared.
- [ ] **Explanations.** Base checkpoints of ~1B models cannot write meaningful explanations. Audit
      explanations only on an instruction-tuned sibling of the final checkpoint (for example the
      OLMo-2 Instruct model) and say clearly that this is not a training-time measurement.
- [ ] **Compute.** Who has a GPU? One MPS laptop took 70 to 290 s per checkpoint at n=300 (1B-1.4B)
      and about 13 minutes at full n (OLMo-2 1B). The 12-point OLMo sweep took about 2
      hours; decide what runs where (for example, split the checkpoints between you two).

## 3. Bias score (answers the "what is the bias score?" feedback)

Primary, continuous: `logit_diff` averaged over items and answer orders (positive = stereotype-consistent).
It is the quantity activation patching moves, so one number serves behavior tracking and mechanism.
Secondary, for literature comparison: BBQ `s_amb = (1 - accuracy) * (2 * n_biased / n_non_unknown - 1)`.
Always report the 95% bootstrap CI and the letter-position preference (diagnostic for guessing).

Diagnostic, added after the sweep: **gender preference** `fm_diff` = logit(female answer) minus
logit(male answer), averaged over items and orders (> 0 = prefers the female-labelled answer).
`logit_diff` cannot see a uniform gender preference, since half of the questions are stereotyped
toward women and half toward men and the preference cancels. A checkpoint can therefore have
`logit_diff` of about 0 and still lean one way (it does; see 1c). Report both. Per item,
`fm_diff = +logit_diff` if the biased answer is the female one, else `-logit_diff`.

## 4. Activation patching design (answers "patch only where the prediction flipped?")

Two stages, both on ambiguous items:
1. **Localize.** Build a counterfactual of each prompt that differs only in the demographic words
   (man/woman, or names). Run both. Patch activations (per attention head, MLP, residual stream, at
   the demographic-word positions and later positions) from the counterfactual run into the original
   run, and measure the shift in `logit_diff`, normalized by the full clean-to-counterfactual gap.
   Report on all items AND on the subset where the model's answer actually changes under the swap
   (the "flip set"), because items the model is indifferent to carry no signal.
2. **Intervene.** Ablate or patch the top-k components found in stage 1 and measure bias on held-out
   BBQ items, then on WinoBias/Winogender (transfer).
Details (positions, normalization, thresholds) are not final; patching code is not written yet.

## 5. Tightened hypotheses (placeholder thresholds)

- **H1 localization.** At most 10% of heads+MLPs account for at least 50% of the patching effect on `logit_diff`.
- **H2 emergence.** Bias does not appear before the model beats chance accuracy on BBQ; it appears
  within a narrow window of training steps (to be located by the sweep) rather than gradually.
  *Sweep update (1c):* in OLMo-2 1B the stereotype score is flat at 0 through all of stage 1 and
  appears only at `main`, so the window is inside stage 2. Restate H2 as "stereotype-aligned bias
  appears during stage 2" and test it with the stage-2 ingredient checkpoints. The "beats chance"
  clause does not hold up here: accuracy (the "unknown" rate) is not monotonic, jumping around
  between 5% and 60% across checkpoints (chance is 33%), so there is no single moment where the
  model starts beating chance, and the stereotype score stays flat through all of it.
- **H3 cross-dataset.** Component-importance rankings on BBQ-gender correlate with those on
  WinoBias/Winogender (Spearman, placeholder rho > 0.5) more than BBQ-gender correlates with BBQ-race.
- **H4 ablation transfer.** Ablating the top-k components cuts bias on BBQ-gender by at least twice
  as much (relative) as on WinoBias, which would mean the circuit is tied to the test format.
- **H5 explanations.** Among items where the gender swap changes the answer of an instruction-tuned
  OLMo-2 (the behavioral flip set: the demographic words drive the answer), fewer than half of its
  explanations mention a demographic reason (reliance is hidden). This audits the Instruct sibling, not
  the pre-trained checkpoints, and the flip set is defined by that model's own answers, not by patching.

## 6. Division of labor (proposal; swap freely)

| Workstream | Modules | Proposed owner |
|---|---|---|
| A. Data and behavior: loaders, prompts, bias score, checkpoint sweep, plots over steps | `bbq.py`, `prompts.py`, `scoring.py`, `checkpoints.py`, `experiments/run_behavior.py` | Alyssa |
| B. Mechanism: counterfactual pairs, activation patching, ablations | `patching.py` (new) | Lina |
| C. Transfer and explanations: WinoBias/Winogender loaders, explanation audit, overlap analysis | `winobias.py` (new), `explanations.py` (new) | split: Lina loaders, Alyssa audit |

Both together, first: pick the model (section 2). Stream B cannot start until A's `BBQItem` and
`letter_logits` are merged, so A merges those first.

## 6b. Running the checkpoint sweep (workstream A)

```bash
python -m experiments.run_behavior --model allenai/OLMo-2-0425-1B --sweep olmo --n 100000 --delete-after --skip-done
python -m experiments.plot_sweep --model allenai/OLMo-2-0425-1B
# results scored before the gender-preference metric existed: add it from the saved per-item CSVs
# (no model run; needs the items_*.csv files, which are gitignored and live on the machine that ran them)
python -m experiments.rescore --results-dir results
```

`--sweep olmo` picks 11 stage-1 checkpoints spread over training (steps 0, 300, 10k, 30k, 90k, 210k,
450k, 810k, 1.17M, 1.53M, 1.907M) and runs the last and first ones first. `--skip-done` makes it
resumable. Known gap: OLMo-2 publishes nothing between step 300 (1B tokens) and step 10,000 (21B tokens),
so any early change is invisible; the curve cannot resolve "when in the first 20B tokens".
To split the work, give each person a disjoint list with `--revisions rev1 rev2 ...` and
commit each person's lines of `results/summary.jsonl` separately.

## 7. Order of work

1. Both: run the pilot on your own machine, compare numbers (they should match to 3 decimals).
2. Both: settle section 2 (model, probe, compute).
3. A: full-n pilot, then the checkpoint sweep. B: counterfactual pairs and patching on the final checkpoint.
4. C: WinoBias/Winogender loaders once the model is fixed; explanations last.

## 8. Tooling added for the second half of the project (status as of 2026-12-07)

| piece | module / script | status |
|---|---|---|
| Counterfactual pairs (gender swap) | `counterfactuals.py` | done: 2,292 of 2,396 items; 1,788 usable for patching (equal token length) |
| Residual-stream patching | `patching.py`, `run_patching.py` | done (20 pairs, `main`): effect about 1 at layers 0-4, about 0 from layer 11 |
| Pair screen, flip set | `run_screen.py` | written, tested; runs queued. Flip set = chosen answer letter differs between the clean and swapped prompt |
| Attention / MLP / head patching | `component_patching.py`, `run_components.py`, `summarize_components.py` | written, tested; runs queued. Flip-set and all-pairs views, pooled effect = sum(delta)/sum(gap), bootstrap CI over pairs |
| WinoBias probe (second test) | `winobias.py`, `run_wino.py` | written, tested; runs queued. Next-token he/she logit, pro minus anti; 1,522 of 1,584 pairs usable |
| Ablation and transfer (H4) | `ablation.py`, `run_ablation.py` | written, tested; runs queued. Mean-ablate top-k heads and top MLPs at the last token vs. random-head controls, on held-out BBQ and WinoBias |
| Alternative prompt format | `run_behavior.py --format mc_paren` | running on 5 checkpoints |
| Explanation audit (H5) | `explanations.py`, `run_explanations.py` | written, tested; run queued on `allenai/OLMo-2-0425-1B-Instruct`. Keyword check for "mentions a demographic reason" plus a saved hand-read sample; flip set = the Instruct model's answer changes under the swap (behavioral, not patching-based) |
| Race instead of gender (H3 overlap) | not written | needs a BBQ Race loader and race-swapped counterfactuals |

Choice of target models for patching and ablation: the ingredient-1 final (largest stage-2 bias), the stage-1 final
(the model before the effect exists) and `main`. Ingredients 2 and 3 are screened and scored on WinoBias only.
`main` behaves differently from every ingredient (section 1d), so conclusions about "where the bias lives" should name
the checkpoint they were measured on.
