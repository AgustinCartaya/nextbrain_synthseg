#!/usr/bin/env bash
# Hemisphere pipeline, steps 2 + 3: predict_hemis.sh then merge_hemis.sh, one after the other
# (step 1, the split, is data/real/mrixfields/images/hemis/split_all.sh, already done).
# Detached: survives closing the terminal.
#   bash run_hemis.sh <exp> [gpus]          # default "0 1 2 3"; FOLD=<k> for another fold (default 0)
# Log: <exp>/predictions/mrixfields/hemis_fold<FOLD>/logs/run_hemis_*.log
# Before the reorganization: predictions_emis/fold_0/run_predict_merge.sh (nxb16), run_steps_2_3.sh (nxb18).
set -uo pipefail
CODE=$(cd "$(dirname "$0")" && pwd)
ME_ROOT=$(cd "$CODE/../../.." && pwd)
EXP_ARG=${1:?"usage: bash run_hemis.sh <exp> [gpus]"}
if [ -d "$EXP_ARG" ]; then EXP_DIR=$(cd "$EXP_ARG" && pwd); else EXP_DIR=$ME_ROOT/experiments/nnunet/$EXP_ARG; fi
export FOLD=${FOLD:-0}
V=$EXP_DIR/predictions/mrixfields/hemis_fold$FOLD
mkdir -p "$V/logs"
if [ -z "${_RUN_BG:-}" ]; then
    log="$V/logs/run_hemis_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi
GPUS=${2:-0 1 2 3}

echo "$(date) prediction: predict_hemis.sh $EXP_ARG \"$GPUS\""
_PRED_BG=1 bash "$CODE/predict_hemis.sh" "$EXP_ARG" "$GPUS" > "$V/logs/predict_$(date +%Y%m%d_%H%M%S).log" 2>&1
rc=$?
echo "$(date) prediction exit code $rc"
[ $rc -eq 0 ] || { echo "prediction failed: not merging"; exit 1; }

echo "$(date) merge: merge_hemis.sh $EXP_ARG"
bash "$CODE/merge_hemis.sh" "$EXP_ARG"
echo "$(date) all done"
