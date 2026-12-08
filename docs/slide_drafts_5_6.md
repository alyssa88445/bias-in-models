# Text on slides 5 and 6 (put into the deck 2026-12-07 from finished runs)

Numbers: results/patching (components, repooled heads), results/ablation. Figures: results/figures/slide_heads.png and
slide_ablation.png (full versions: heads_compare.png, ablation.png). Update after the I2/I3 screens and the
race/WinoBias patching land.

## Slide 5. WHERE: which heads and MLPs carry the gender signal

Left card, "Layer by layer (375 flip pairs, released model)":
- Name tokens: effect 0.9 to 1.0 up to layer 6, about 0 from layer 11
- Last token: about 0 until layer 10, then +0.58 at layer 11 and +0.81 at layer 12
- Layers 14 and 15: effect 1.0, the output itself
- The gender signal moves into the answer at layers 11 to 13.

Right card, "Top heads at the last token": figure (run 1 final and released model, top 5, 95% intervals), then
"3 of 160 heads cover half the effect." and "The top heads differ between checkpoints, so it is a few late heads,
not one named head."

Facts behind it, not on the slide:
- Run 1 final: L10.H2 +0.80, L13.H2 +0.33. Released model: L11.H2 +0.47, L13.H13 +0.37, L15.H3 +0.21.
- Rank agreement of the heads (|gap|-weighted, layers 6 to 15): stage 1 vs run 1 Spearman 0.43; run 1 vs released
  model -0.01 (2 heads shared in the top 10); stage 1 vs released model 0.10. Gap scales differ (stage-1 median
  |gap| 0.15 vs 0.64): compare rankings, not effect sizes. The released model averages three runs.
- Layer-15 MLP effect is -0.7 to -1.0 at every checkpoint, stage 1 included: a generic final-layer effect, not
  gender-specific. Left off the slide.
- Stage-1 final effects are small (top head +0.17): its BBQ gaps are tiny and noisy.

## Slide 6. DOES IT GENERALIZE? Removing those components, on BBQ and on WinoBias

Left card: WinoBias, run-1 final, +0.317 (95% interval +0.231 to +0.404); picks the pro-stereotype pronoun 57% of the
time; already +0.37 after stage 1.

Right card, "Ablation result (H4)": figure (BBQ run 1 at k=5/10/20; WinoBias k=20 at stage 1, run 1, released), then
"BBQ, run 1: top 5 heads -89%, random +5%. WinoBias, top 20: -43% run 1, -29% stage 1, -20% released." and
"BBQ heads also matter for WinoBias, but less."

Facts behind it, not on the slide:
- BBQ ablation can only be tested in run 1: held-out baseline +0.024 (95% interval +0.005 to +0.044, 600 items). At
  stage 1 (+0.002) and in the released model (+0.004) the interval includes 0.
- At k=20, 20 random heads also cut run-1 BBQ by about half (range +0.001 to +0.019), so the small sets are the
  clean test.
- WinoBias, random 20 heads: -2% (stage 1), -1% (run 1), -10% (released, range +0.298 to +0.390: the top-20 result
  +0.303 is inside it). Top 5 and top 10 on WinoBias are inside the random range at stage 1 and in the released model.
- Ablation is at the last token only, with mean replacement; other routes may compensate.
- The top-k sets come from rankings that differ between checkpoints (slide 5).
