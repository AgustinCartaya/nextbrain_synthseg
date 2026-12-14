#!/usr/bin/env bash
# e003_hemis_vs_e001_hemis: paired comparison of e003 nxb18 hemis_fold0 ("e003") vs e001 nxb16 hemis_fold0 ("e001"),
# both vs NextBrain mapped to the 16 nxb16 structures. Written 2026-11-29. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python compare.py \
    --ref "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0/results/per-case.csv" --ref_name e001 \
    --cand "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv" --cand_name e003 \
    --out_dir "$ME/evaluation/mrixfields/nxb16/e003_hemis_vs_e001_hemis/results" --prefix compare_nxb16 \
    > "$ME/evaluation/mrixfields/nxb16/e003_hemis_vs_e001_hemis/compare.log" 2>&1
# notebook (needs results/ above and the evaluations + predictions of both; computes results/brainstem_union-* and
# results/caudate_on-background_* if missing):
# cd "$ME/evaluation/mrixfields/nxb16/e003_hemis_vs_e001_hemis" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
