#!/usr/bin/env bash
# hemis_fold0
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python evaluate_nextbrain.py --exp e001_nxb16_synth-fixed-nxb16_resencM --variant hemis_fold0 --workers ${WORKERS:-48} > "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0/eval_3T_7T.log" 2>&1
# notebook (vs NextBrain only; needs only results/ of this evaluation; hemis vs whole: ../_comparisons/hemis_fold0_vs_complete_ens5/):
# cd "$ME/experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM/evaluation/mrixfields/nextbrain_nxb16/hemis_fold0" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
