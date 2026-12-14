#!/usr/bin/env bash
# e006 complete_fold0 (whole MRIxFields images, fold 0) vs NextBrain, on the 16 nxb16 structures (7T only). Run from anywhere.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$HERE" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
# evaluate_nextbrain.py still imports from libraries/new_nextbrain_utils, which moved to libraries/nxb_mappings
# (same nxb16 groups); PYTHONPATH makes the import resolve without editing the shared script (as in e005).
export PYTHONPATH="$ME/../libraries/nxb_mappings${PYTHONPATH:+:$PYTHONPATH}"
# explicit folders: with --exp the script writes to evaluation/<test_set>/nextbrain_nxb16/ (its GT_NAME), not nextbrain_nxb18/
EXP=$ME/experiments/nnunet/e006_nxb18_synth-fixed-nxb18-wb_resencM
python evaluate_nextbrain.py --label_space nxb18 \
    --pred_dir "$EXP/predictions/mrixfields/complete_fold0" \
    --gt_dir "$ME/data/real/mrixfields/gt/nextbrain/nxb16" \
    --out_dir "$HERE/results" --fields 7T --workers ${WORKERS:-48} > "$HERE/eval_7T.log" 2>&1
