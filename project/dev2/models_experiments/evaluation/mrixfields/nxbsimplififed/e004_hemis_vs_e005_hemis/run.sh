#!/usr/bin/env bash
# e004_hemis_vs_e005_hemis (nxbsimplified): paired comparison of e004 hemis_fold0 ("e004") vs e005 hemis_fold0 ("e005")
# on the 230 nxbsimplified structures (raw predictions vs NextBrain native simplified), MRIxFields 7T only.
# Both models learn nxbsimplified-csf (233 labels) from the same label maps; e004 images from the nxb18 intensity tree,
# e005 from the nxbsimplified tree. Written 2026-12-08 from ../../nxb16/e004_hemis_vs_e005_hemis/run.sh; uses the leaf
# script compare_nxbsimplified.py (pairs on label value: e004 / e005 name 611 / 846 differently). Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python "$HERE/compare_nxbsimplified.py" \
    --ref "$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results/per-case.csv" --ref_name e005 \
    --cand "$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxbsimplified/hemis_fold0/results/per-case.csv" --cand_name e004 \
    --out_dir "$HERE/results" --prefix compare_nxbsimplified > "$HERE/compare.log" 2>&1
# notebook (needs results/ above, both evaluations' results/ incl. confusion_7T.npz, and the raw predictions
# hemis_fold0 of both; the NextBrain native segmentations are simplified on the fly for the image figures):
# cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
