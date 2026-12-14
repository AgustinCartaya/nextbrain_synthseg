#!/usr/bin/env bash
# <exp> fold0 on synthetic case-0 images of nxb-5subj-csf/nxb18/v0 (template 0 = case-1, held out by fold 0; the data
# e004 was trained on), one set: case-0_first-50 (the first 50 case-0 images, 19 intensity classes each).
# Predictions: <exp>/predictions/synthetic/<synth>/fold0/<set>/ (label indices; e004: links to its nnU-Net fold_0/validation
# export; e005: nnUNetv2_predict of e005/predictions/synthetic/<synth>/run.sh), <synth> = name of ../.. (synth-fixed-nxb18)
# vs labels/nxbsimplified-csf of the data (indices), 232 structures (every label but background).
# The CSV (same images for e004 and e005) is e004/predictions/synthetic/<synth>/<set>.csv.
# Run from anywhere. Same file in e004 and e005.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$(cd "$HERE/../../../../.." && pwd)                  # the experiment of this leaf
SYN=$(basename "$(cd "$HERE/../.." && pwd)")             # synthetic data set (= predictions/synthetic/<SYN>)
PS=$EXP/predictions/synthetic/$SYN
CSV_DIR=$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/predictions/synthetic/$SYN
SETS="case-0_first-50"
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
python "$HERE/evaluate_synthetic.py" \
    --pred_dir "$PS/fold0" \
    --csv_dir "$CSV_DIR" \
    --sets $SETS \
    --out_dir "$HERE/results" --workers ${WORKERS:-16} > "$HERE/eval.log" 2>&1
# code used
mkdir -p "$HERE/meta/code-snapshot"
cp "$HERE/run.sh" "$HERE/evaluate_synthetic.py" "$ME/evaluation/code/evalcommon.py" "$HERE/meta/code-snapshot/"
for s in $SETS; do cp "$CSV_DIR/$s.csv" "$HERE/meta/code-snapshot/"; done
if [ -f "$CSV_DIR/make_csv_and_links.py" ]; then cp "$CSV_DIR/make_csv_and_links.py" "$HERE/meta/code-snapshot/"; fi
if [ -f "$PS/run.sh" ]; then cp "$PS/run.sh" "$HERE/meta/code-snapshot/predict_run.sh"; fi
# notebook: cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
