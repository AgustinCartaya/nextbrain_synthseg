#!/usr/bin/env bash
# complete_ens5
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python evaluate_nextbrain.py --exp e003_nxb18_synth-fixed-nxb18_resencM --variant complete_ens5 --workers ${WORKERS:-48} > "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/complete_ens5/eval_3T_7T.log" 2>&1
# notebook (vs NextBrain only; needs only results/ of this evaluation):
# cd "$ME/experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/complete_ens5" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
