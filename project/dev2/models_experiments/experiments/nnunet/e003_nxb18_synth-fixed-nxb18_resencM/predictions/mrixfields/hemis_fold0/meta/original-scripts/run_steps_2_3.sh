#!/usr/bin/env bash
# Runs step 2 (predict_hemis.sh) and step 3 (merge_hemis.sh) one after the other, after step 1
# (images_emis/split_all.sh) has finished. Detached: survives closing the terminal.
#   bash run_steps_2_3.sh [gpus]          # default "1 2 3"
# Log: logs/run_steps_2_3_*.log
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/logs"
if [ -z "${_RUN_BG:-}" ]; then
    log="$HERE/logs/run_steps_2_3_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi
GPUS=${1:-1 2 3}

# step 1 is finished when its newest launcher log (images_emis/logs/split_*.log) says "finished:"
SPLIT_LOGS=/home/agustin/phd/synthseg_nextbrain/project/dev2/models_training/fixed_tree_training/data_shared/test/mrixfields/images_emis/logs
echo "$(date) waiting for the hemisphere split (images_emis/split_all.sh) to finish"
until last=$(ls -t "$SPLIT_LOGS"/split_*.log 2>/dev/null | head -1) && [ -n "$last" ] && grep -q '^finished:' "$last"; do
    sleep 60
done
echo "$(date) split finished: $(grep '^finished:' "$last")"

echo "$(date) step 2: predict_hemis.sh \"$GPUS\""
_PRED_BG=1 bash "$HERE/predict_hemis.sh" "$GPUS" > "$HERE/logs/predict_$(date +%Y%m%d_%H%M%S).log" 2>&1
rc=$?
echo "$(date) step 2 exit code $rc"
[ $rc -eq 0 ] || { echo "step 2 failed: not merging"; exit 1; }

echo "$(date) step 3: merge_hemis.sh"
bash "$HERE/merge_hemis.sh"
echo "$(date) all done"
