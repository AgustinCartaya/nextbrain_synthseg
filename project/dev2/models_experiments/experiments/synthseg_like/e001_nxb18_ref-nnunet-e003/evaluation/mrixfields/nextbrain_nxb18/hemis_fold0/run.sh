#!/usr/bin/env bash
# hemis_fold0 vs NextBrain (16 nxb16 structures; ventricles / CSF in per-case_csf.csv), 3T T1w / T2w / FLAIR.
# Same evaluation as experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM/evaluation/mrixfields/nextbrain_nxb18/hemis_fold0
# (evaluation/code/evaluate_nextbrain.py, read only). Called at the end of predictions/.../hemis_fold0/run.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
EXP=$(cd "$HERE/../../../.." && pwd)
ME=$(cd "$EXP/../../.." && pwd)                                   # models_experiments
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nxb
cd "$ME/evaluation/code"
python evaluate_nextbrain.py --label_space nxb18 --pred_dir "$EXP/predictions/mrixfields/hemis_fold0" \
    --out_dir "$HERE/results" --contrasts T1w,T2w,FLAIR --fields 3T --workers ${WORKERS:-48} > "$HERE/eval_3T.log" 2>&1
tail -12 "$HERE/eval_3T.log"
# notebook (needs results/ of this evaluation and the nnU-Net e003 hemis_fold0 predictions / results):
# cd "$HERE" && python make_results_visual.py && jupyter nbconvert --to notebook --execute --inplace results-visual.ipynb
