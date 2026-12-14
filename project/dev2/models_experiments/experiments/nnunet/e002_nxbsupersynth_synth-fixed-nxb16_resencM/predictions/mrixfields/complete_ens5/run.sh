#!/usr/bin/env bash
# complete_ens5
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
# 5-fold ensemble on the whole MRIxFields images (background job, GPUs "0 1 2 3" by default)
bash "$ME/experiments/nnunet/code/predict_testset.sh" e002_nxbsupersynth_synth-fixed-nxb16_resencM "$@"
