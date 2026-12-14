#!/usr/bin/env bash
# e004_hemis_vs_e005_hemis: paired comparison of e004 hemis_fold0 ("e004") vs e005 hemis_fold0 ("e005"), both
# nxbsimplified-csf models (233 labels) merged to nxb18, scored vs NextBrain mapped to the 16 nxb16 structures,
# MRIxFields 7T only. e004 = images from the nxb18 intensity tree, e005 = images from the nxbsimplified tree (same
# label maps, same label space). Written 2026-12-08 from ../e003_hemis_vs_e001_hemis/run.sh. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python compare.py \
    --ref "$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv" --ref_name e005 \
    --cand "$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0/results/per-case.csv" --cand_name e004 \
    --out_dir "$ME/evaluation/mrixfields/nxb16/e004_hemis_vs_e005_hemis/results" --prefix compare_nxb16 \
    > "$ME/evaluation/mrixfields/nxb16/e004_hemis_vs_e005_hemis/compare.log" 2>&1
# notebook (needs results/ above and the evaluations + predictions of both; computes results/brainstem_union-* and
# results/caudate_on-background_* if missing):
# cd "$ME/evaluation/mrixfields/nxb16/e004_hemis_vs_e005_hemis" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
