#!/usr/bin/env bash
# Runs the prediction (predict_hemis.sh) and then the merge (merge_hemis.sh) of the nxb16 hemispheres.
# The split (images_emis/split_all.sh) is already done. Detached: survives closing the terminal.
#   bash run_predict_merge.sh [gpus]          # default "0 1 2 3"
# Log: logs/run_predict_merge_*.log
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/logs"
if [ -z "${_RUN_BG:-}" ]; then
    log="$HERE/logs/run_predict_merge_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi
GPUS=${1:-0 1 2 3}


echo "$(date) prediction: predict_hemis.sh \"$GPUS\""
_PRED_BG=1 bash "$HERE/predict_hemis.sh" "$GPUS" > "$HERE/logs/predict_$(date +%Y%m%d_%H%M%S).log" 2>&1
rc=$?
echo "$(date) prediction exit code $rc"
[ $rc -eq 0 ] || { echo "prediction failed: not merging"; exit 1; }

echo "$(date) merge: merge_hemis.sh"
bash "$HERE/merge_hemis.sh"
echo "$(date) all done"
