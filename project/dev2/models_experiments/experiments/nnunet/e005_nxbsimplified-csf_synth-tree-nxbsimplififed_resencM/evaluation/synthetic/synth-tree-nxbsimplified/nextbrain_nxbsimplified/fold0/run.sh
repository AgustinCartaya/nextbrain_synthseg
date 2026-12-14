#!/usr/bin/env bash
# <exp> fold0 on synthetic case-0 images of nxb-5subj-csf/nxbsimplified/v0 (template 0 = case-1, held out by fold 0),
# two sets: all_gaussians (> 200 intensity classes, 31 images) and 20l_gaussians (< 20, 35 images).
# Predictions: <exp>/predictions/synthetic/<synth>/fold0/<set>/ (label indices; e005: links to its nnU-Net fold_0/validation
# export; e004: nnUNetv2_predict of e004/predictions/synthetic/<synth>/run.sh), <synth> = name of ../.. (synth-tree-nxbsimplified)
# vs labels/nxbsimplified-csf of the data (indices), 232 structures (every label but background).
# Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$(cd "$HERE/../../../../.." && pwd)                  # the experiment of this leaf
SYN=$(basename "$(cd "$HERE/../.." && pwd)")             # synthetic data set (= predictions/synthetic/<SYN>)
PS=$EXP/predictions/synthetic/$SYN
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
python "$HERE/evaluate_synthetic.py" \
    --pred_dir "$PS/fold0" \
    --csv_dir "$PS" \
    --sets all_gaussians 20l_gaussians \
    --out_dir "$HERE/results" --workers ${WORKERS:-16} > "$HERE/eval.log" 2>&1
# code used
mkdir -p "$HERE/meta/code-snapshot"
cp "$HERE/run.sh" "$HERE/evaluate_synthetic.py" "$ME/evaluation/code/evalcommon.py" "$HERE/meta/code-snapshot/"
cp "$PS/case-0_all_gaussians.csv" "$PS/case-0_20l_gaussians.csv" \
   "$HERE/meta/code-snapshot/"
[ -f "$PS/run.sh" ] && cp "$PS/run.sh" "$HERE/meta/code-snapshot/predict_run.sh"
# notebook: cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
