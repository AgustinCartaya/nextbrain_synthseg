#!/usr/bin/env bash
# e005 fold0 on the 5 NextBrain ex vivo hemispheres (predictions/nextbrain_5cases/fold0, raw nxbsimplified-csf,
# 0.2 mm) vs the NextBrain manual labels converted to nxbsimplified, on 231 structures (230 + ventricles).
# Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
python "$HERE/evaluate_nxbsimplified.py" \
    --pred_dir "$EXP/predictions/nextbrain_5cases/fold0" \
    --gt_dir "$ME/data/real/nextbrain_5cases/gt/nextbrain_manual/nxbsimplififed" \
    --out_dir "$HERE/results" --workers ${WORKERS:-5} > "$HERE/eval.log" 2>&1
# code used
mkdir -p "$HERE/meta/code-snapshot"
cp "$HERE/run.sh" "$HERE/evaluate_nxbsimplified.py" "$ME/evaluation/code/evalcommon.py" "$HERE/meta/code-snapshot/"
cp "$EXP/predictions/nextbrain_5cases/fold0/run.sh" "$HERE/meta/code-snapshot/predict_run.sh"
cp "$EXP/predictions/nextbrain_5cases/fold0/resample.py" "$HERE/meta/code-snapshot/predict_resample.py"
# notebook: cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
