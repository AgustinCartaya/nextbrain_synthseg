#!/usr/bin/env bash
# e006 complete_fold0 (whole MRIxFields images, fold 0) vs SuperSynth: ventricles and CSF (7T only). Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python evaluate_supersynth.py --protocol ventricles-csf --exp e006_nxb18_synth-fixed-nxb18-wb_resencM --variant complete_fold0 --fields 7T --workers ${WORKERS:-32} > "$HERE/eval_7T.log" 2>&1
