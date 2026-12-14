#!/usr/bin/env bash
# complete_fold0: fold 0 on the whole MRIxFields 7T images (3T not predicted, user request 2026-12-08) (the training data is whole brain: no hemisphere variant).
# Run from anywhere (env with conda); background job, GPUs "0 1 2 3" by default.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=e006_nxb18_synth-fixed-nxb18-wb_resencM
FOLDS="0" OUT="$ME/experiments/nnunet/$EXP/predictions/mrixfields/complete_fold0" \
    bash "$ME/experiments/nnunet/code/predict_testset.sh" "$EXP" --fields 7T "$@"
