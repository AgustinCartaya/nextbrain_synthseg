#!/usr/bin/env bash
# e005 hemis_fold0 (raw nxbsimplified-csf, MRIxFields 7T) vs NextBrain native converted to nxbsimplified,
# on the 230 nxbsimplified structures. Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
python "$HERE/evaluate_nxbsimplified.py" \
    --pred_dir "$EXP/predictions/mrixfields/hemis_fold0" \
    --gt_dir "$ME/data/real/mrixfields/gt/nextbrain/native" \
    --out_dir "$HERE/results" --fields 7T --workers ${WORKERS:-24} > "$HERE/eval_7T.log" 2>&1
