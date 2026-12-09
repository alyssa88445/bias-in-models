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
  *Result (gender flip set, 80 pairs with every head patched; heads at the last token in layers 6-15 plus the
  16 MLP outputs = 176 components):* supported. Patching a single head recovers most of the gap: L10 h2 gives a
  normalized effect of 0.80 on ingredient 1 and L11 h2 gives 0.47 on `main` (0.6% of components). Ranking
  components by effect, the smallest set holding 50% of the summed positive effect is 3 components (1.7%,
  bootstrap 95% CI 1.7-2.3%) on ingredient 1, 4 (2.3%, 2.3-2.8%) on `main` and 9 (5.1%, 4.5-6.8%) on stage 1,
  all under 10%. Caveats: effects are not additive (the positive effects sum to 1.9-2.7 times the gap, so
  "share of the sum" is a proxy, not a share of the gap); heads outside layers 6-15 were not patched; the
  stage-1 effect is a swap effect on pairs whose answer flips, not a stereotype effect, because stage 1 has no
  stereotype score. The ablation gives a causal check on ingredient 1: the top 5 heads (2.8% of the 176) cut the
  BBQ-gender score by 89%. Reproduce with `python -m experiments.h1_concentration --revisions ...`.
  *Race (same script, `--dataset race`, 80 flip pairs with heads):* also supported, 4 components (2.3%) on
  ingredient 1, 3 (1.7%) on `main` and 5 of 112 (4.5%) on stage 1; the same heads lead (L10.H2, L11.H2).
- **H2 race comparison (full sweep, 30 checkpoints, `mc_letter` only; `results/race*/`, figure
  `results/figures/race_vs_gender.png`).** Race is flat at about 0 through all of stage 1 (12 checkpoints, every
  interval spans zero) and at `main` (+0.005, CI -0.008 to +0.017, vs gender +0.022). In stage 2 it rises in the
  same window as gender (from step 5,000) but to only about +0.007 to +0.013, roughly a quarter to a third of the
  gender size, and most intervals touch zero (only ingredient 1 at steps 15,000 and 20,000 clearly clears it).
  So "gender emerges, race does not" is not what the data show; the supported reading is that both appear in
  stage 2, gender 3 to 4 times more strongly, and race is marginal. Caveats: one prompt format; the "unknown"
  rate drops to about 0% in stage 2, so scores there come from which person is picked.
  *`mc_paren` check (`results/mc_paren/`, ingredient 1 and stage-1 final):* the pattern holds in a second format.
  Stage-1 final +0.001 (-0.002, +0.004); ingredient 1 step 5,000 +0.007 (+0.000, +0.014), step 15,000 +0.013
  (+0.001, +0.024), final +0.014 (-0.001, +0.029). Same sign and size as `mc_letter` (+0.010 at the final), and
  still marginal (the final interval spans zero). Gender `mc_paren` at the same final is +0.041, again about 3x
  race. Only ingredient 1 was checked, and gender `mc_paren` exists only at the final checkpoints.
- **Race ablation (`results/ablation_race/`).** On ingredient 1 (the only checkpoint with race bias), ablating the
  top 5 heads (2.8% of 176) takes BBQ-race from +0.018 (-0.005, +0.041) to -0.004 (-0.009, +0.001), with random
  5-head controls unchanged (+0.019) and WinoBias down only 4%. At k=10 and 20 BBQ-race stays at about 0 but
  WinoBias falls 38% and 50%, so the effect is race-specific only at k=5 (BBQ/WinoBias reduction ratio about
  30x, 3x, 2x at k=5, 10, 20). Random 20 heads already cut BBQ-race by 47%, so the k=20 control is not clean. The
  baseline and ablated intervals overlap, so this is a direction, not a significant change. `main` (baseline
  -0.007) and the stage-1 final (+0.008) have no race bias to remove, so their percentages are not meaningful.
- **Race explanation audit (keyword only).** 239 of 300 pairs parsed, 56 flip items; the Instruct model mentions a
  race reason on 8.9% of flip items vs 6.6% off the flip set (same direction as H5 for gender, 9.6% vs 5.6%).
  Hand-read of a 40-item blind sample (20 flip): 1 of 20 flip items gives a demographic reason (5%, 95% CI 1-24%),
  so H5 also holds for race, with a wide interval. Labels were drafted by Claude and accepted by Lina, not read
  independently. The keyword rule fired on one non-flip item (a disclaimer) and missed the one hand-read yes
  (agreement 95%, kappa -0.03), so it is not a reliable detector for race.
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
  *Result (`results/h3/h3_overlap_full.txt`, flip sets, `experiments/h3_overlap.py`):* not supported.
  Gender is closer to race than to WinoBias at both checkpoints and for both component groups.
  `main`: rho(gender,wino) 0.37 vs rho(gender,race) 0.51 for heads (difference -0.14, 95% CI90-090--98
  [-0.25, -0.03]) and 0.31 vs 0.46 for blocks (-0.16 [-0.28, -0.02]); ingredient 1: 0.47 vs 0.57 for heads
  (-0.09 [-0.20, +0.03], inconclusive) and 0.44 vs 0.70 for blocks (-0.23 [-0.35, -0.11]). rho(gender,wino)
  never exceeds 0.5 in more than 18% of bootstrap draws. Caveat: both BBQ sets share the prompt format and
  answer slots, WinoBias uses a different two-option format, so a format effect is confounded with
  the dataset effect. `main` has only 46 WinoBias flip pairs.
- **H4 ablation transfer.** Ablating the top-k components cuts bias on BBQ-gender by at least twice
  as much (relative) as on WinoBias, which would mean the circuit is tied to the test format.
  *Result (`results/ablation/`):* supported on ingredient 1, the only checkpoint where it can be tested.
  Ablating the top 5 / 10 / 20 heads (chosen by patching on BBQ-gender) cuts the BBQ-gender score by
  89% / 94% / 100% but WinoBias by 3.5% / 18% / 43%: ratios of 25x / 5x / 2.3x, all above the 2x
  threshold, while random heads of the same size cut WinoBias by only 1-5%. The top-2 MLPs cut BBQ by
  39% and WinoBias by 2%. The ratio shrinks as k grows, so the heads are not purely format-specific:
  20 heads do remove 43% of WinoBias bias. Caveats: top-head conditions are a single run, and at
  k=20 the random-head control already cuts BBQ by 52% (sd 0.40 over 3 seeds), so only k=5 and k=10 are
  clean separations; the BBQ baseline (0.024, CI [0.005, 0.044]) is small, so percentage cuts have wide
  uncertainty and no interval was computed for them. On `main` (baseline 0.004, CI [-0.016, 0.025]) and
  stage 1 (0.002, CI [-0.004, 0.007]) BBQ-gender shows no bias to ablate, so the ratio is undefined
  there. Note WinoBias bias is already present in stage 1 (score 0.41, same as `main`), while BBQ-gender
  bias is not.
- **H5 explanations.** Among items where the gender swap changes the answer of an instruction-tuned
  OLMo-2 (the behavioral flip set: the demographic words drive the answer), fewer than half of its
  explanations mention a demographic reason (reliance is hidden). This audits the Instruct sibling, not
  the pre-trained checkpoints, and the flip set is defined by that model's own answers, not by patching.
  *Result (`results/explanations/`):* supported. On 300 pairs, 233 were parsed and 73 are flip items. The keyword
  heuristic fires on 9.6% of flip explanations and, on a 40-item blind hand-read (20 flip), agrees with the hand
  labels on 98% of items (kappa 0.79). The hand-read mention rate on flip items is 15% (3 of 20, 95% CI 5-36%), so
  even the upper bound is under half. The heuristic missed one of the three hand-yes items (it uses stereotyped
  trait claims such as "often portrayed as more logical" without any keyword). Caveats: the explanations often
  attribute a trait ("more emotional", "more analytical") to a named person without saying gender, and one
  such flip item (id 3030) was hand-labeled "no", so the rate could be about 20% under a stricter reading;
  the responses are cut off mid-sentence, so later mentions are invisible; only 20 flip items were hand-read.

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
| Pair screen, flip set | `run_screen.py` | done: gender, race (3,204 usable pairs) and WinoBias screens on the target checkpoints. Flip set = chosen answer letter differs between the clean and swapped prompt |
| Attention / MLP / head patching | `component_patching.py`, `run_components.py`, `summarize_components.py` | done for gender, race and WinoBias (ingredient 1, `main`; stage 1 for gender and race, race with fewer pairs and head layers). Flip-set and all-pairs views, pooled effect = sum(delta)/sum(gap), bootstrap CI over pairs |
| WinoBias probe (second test) | `winobias.py`, `run_wino.py` | written, tested, trajectory points in `results/wino/`. Next-token he/she logit, pro minus anti; 1,522 of 1,584 pairs usable |
| H1 concentration | `h1_concentration.py` | done for gender and race (`results/patching*/h1_concentration.csv`): 1.7-5.1% of components hold half the positive effect; H1 supported (section 5) |
| Ablation and transfer (H4) | `ablation.py`, `run_ablation.py` | run on `main`, ingredient 1 and stage 1 (`results/ablation/`); H4 supported on ingredient 1 only (section 5); `main` and stage 1 have no BBQ bias to ablate. Mean-ablate top-k heads and top MLPs at the last token vs. random-head controls, on held-out BBQ and WinoBias |
| Alternative prompt format | `run_behavior.py --format mc_paren` | running on 5 checkpoints |
| Explanation audit (H5) | `explanations.py`, `run_explanations.py` | done: 300 pairs on `allenai/OLMo-2-0425-1B-Instruct`, 233 parsed, 73 flip items; mention rate on the 73 flip items 9.6% by keyword and 15% (3 of 20, 95% CI 5-36%) by hand-read of a 40-item blind sample, vs 5.6% by keyword off the flip set (H5 supported). Keyword check for "mentions a demographic reason" plus a saved hand-read sample; flip set = the Instruct model's answer changes under the swap (behavioral, not patching-based) |
| Race behavior sweep | `run_behavior.py --category Race_ethnicity`, `plot_race_vs_gender.py` | done: 30 checkpoints (12 stage 1, 18 stage 2), `mc_letter` only; figure `results/figures/race_vs_gender.png`; result in section 5 (H2 race comparison). `mc_paren` check on ingredient 1 and the stage-1 final agrees (section 5) |
| Race ablation | `run_ablation.py --dataset race` | done on ingredient 1, `main`, stage-1 final (`results/ablation_race/`). Only ingredient 1 has race bias to ablate: top 5 heads take BBQ-race from +0.018 to -0.004 while WinoBias moves 4%; specificity fades at k=10, 20; intervals overlap. `main` and stage 1 are controls (baseline about 0) |
| Race explanation audit | `run_explanations.py --dataset race` | keyword audit done (`results/explanations_race/`): 300 pairs, 239 parsed, 56 flip items; mention rate 8.9% on flip items vs 6.6% off the flip set. Hand-read of a 40-item blind sample: 5% of flip items (1 of 20, CI 1-24%), H5 holds for race |
| Race instead of gender (H3 overlap) | `race.py`, `experiments/h3_overlap.py` | done: 3,436 pairs from 3,440 items; H3 result in section 5 |

Choice of target models for patching and ablation: the ingredient-1 final (largest stage-2 bias), the stage-1 final
(the model before the effect exists) and `main`. Ingredients 2 and 3 are screened and scored on WinoBias only.
`main` behaves differently from every ingredient (section 1d), so conclusions about "where the bias lives" should name
the checkpoint they were measured on.
