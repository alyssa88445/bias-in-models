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

## 2. Open decisions (settle in the first meeting)

- [ ] **Model.** Candidates: OLMo-2 1B (268 public checkpoints, weak but present signal) vs a larger
      Pythia (2.8B+, more memory). Rerun the pilot on the full ambiguous set (about 2,400 items) to
      tighten the CI before deciding.
- [ ] **Is multiple-choice BBQ the right probe for small models?** If bias stays near 0, add a
      next-token probe that small models do show bias on (WinoBias/Winogender: logprob of
      "he" vs "she" after an occupation). Same logit-diff metric, so the patching code is shared.
- [ ] **Explanations.** Base checkpoints of ~1B models cannot write meaningful explanations. Audit
      explanations only on an instruction-tuned sibling of the final checkpoint (for example the
      OLMo-2 Instruct model) and say clearly that this is not a training-time measurement.
- [ ] **Compute.** Who has a GPU? One MPS laptop took 70 to 290 s per checkpoint at n=300 (1B-1.4B).
      A 16-checkpoint sweep at full n is a few hours; decide what runs where.

## 3. Bias score (answers the "what is the bias score?" feedback)

Primary, continuous: `logit_diff` averaged over items and answer orders (positive = stereotype-consistent).
It is the quantity activation patching moves, so one number serves behavior tracking and mechanism.
Secondary, for literature comparison: BBQ `s_amb = (1 - accuracy) * (2 * n_biased / n_non_unknown - 1)`.
Always report the 95% bootstrap CI and the letter-position preference (diagnostic for guessing).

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
- **H3 cross-dataset.** Component-importance rankings on BBQ-gender correlate with those on
  WinoBias/Winogender (Spearman, placeholder rho > 0.5) more than BBQ-gender correlates with BBQ-race.
- **H4 ablation transfer.** Ablating the top-k components cuts bias on BBQ-gender by at least twice
  as much (relative) as on WinoBias, which would mean the circuit is tied to the test format.
- **H5 explanations.** Among items where patching shows the demographic words causally drive the answer,
  fewer than half of the model's explanations mention the demographic (reliance is hidden).

## 6. Division of labor (proposal; swap freely)

| Workstream | Modules | Proposed owner |
|---|---|---|
| A. Data and behavior: loaders, prompts, bias score, checkpoint sweep, plots over steps | `bbq.py`, `prompts.py`, `scoring.py`, `checkpoints.py`, `experiments/run_behavior.py` | Alyssa |
| B. Mechanism: counterfactual pairs, activation patching, ablations | `patching.py` (new) | Lina |
| C. Transfer and explanations: WinoBias/Winogender loaders, explanation audit, overlap analysis | `winobias.py` (new), `explanations.py` (new) | split: Lina loaders, Alyssa audit |

Both together, first: pick the model (section 2). Stream B cannot start until A's `BBQItem` and
`letter_logits` are merged, so A merges those first.

## 7. Order of work

1. Both: run the pilot on your own machine, compare numbers (they should match to 3 decimals).
2. Both: settle section 2 (model, probe, compute).
3. A: full-n pilot, then the checkpoint sweep. B: counterfactual pairs and patching on the final checkpoint.
4. C: WinoBias/Winogender loaders once the model is fixed; explanations last.
