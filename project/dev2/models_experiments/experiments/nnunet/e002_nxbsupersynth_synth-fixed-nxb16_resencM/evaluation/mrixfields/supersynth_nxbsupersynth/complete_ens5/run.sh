#!/usr/bin/env bash
# complete_ens5
# Written by the reorganization of 2026-11-26. Run from anywhere.
set -euo pipefail
ME=$(cd "$(dirname "$0")" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python evaluate_supersynth.py --protocol nxbsupersynth --exp e002_nxbsupersynth_synth-fixed-nxb16_resencM --variant complete_ens5 --workers ${WORKERS:-48} > "$ME/experiments/nnunet/e002_nxbsupersynth_synth-fixed-nxb16_resencM/evaluation/mrixfields/supersynth_nxbsupersynth/complete_ens5/eval_3T_7T.log" 2>&1
# cd "$ME/experiments/nnunet/e002_nxbsupersynth_synth-fixed-nxb16_resencM/evaluation/mrixfields/supersynth_nxbsupersynth/complete_ens5" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
