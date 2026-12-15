#!/usr/bin/env bash
# Rebuild every analysis table and figure from the COMMITTED result files.
# No model, GPU or network is needed (minutes on a laptop).  The model runs that produced the results
# (behavior sweep, screens, component patching, ablation, explanation audit) are listed in README.md;
# this script is the single entry point for everything downstream of them.
#
#   source .venv/bin/activate && ./reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
MODEL=allenai/OLMo-2-0425-1B
S1=stage1-step1907359-tokens4001B
RUN1=stage2-ingredient1-step23852-tokens51B

echo "== 1. unit tests";                      $PY -m pytest -q
echo "== 2. behavior over training (When)"
$PY -m experiments.plot_sweep --model "$MODEL"
$PY -m experiments.plot_stage2 --model "$MODEL"
$PY -m experiments.plot_race_vs_gender
echo "== 3. localization (Where): H1 concentration, gender and race"
$PY -m experiments.h1_concentration --revisions "$S1" main "$RUN1"
$PY -m experiments.h1_concentration --revisions "$S1" main "$RUN1" --dataset race
echo "== 4. how responsive is each checkpoint to the swap"
$PY -m experiments.screen_summary
echo "== 5. cross-dataset rank agreement (H3) and head overlap (instructor feedback)"
$PY -m experiments.h3_overlap --revisions "$S1" main "$RUN1" --wino-dir results/patching_wino | tee results/h3/h3_overlap_full.txt
$PY -m experiments.head_overlap --revisions "$S1" main "$RUN1"
echo "== 6. talk figures"
$PY -m experiments.plot_results
$PY -m experiments.plot_results h3_slide
echo "done"
