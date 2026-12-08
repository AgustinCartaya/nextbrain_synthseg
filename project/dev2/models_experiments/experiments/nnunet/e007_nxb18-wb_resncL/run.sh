#!/usr/bin/env bash
# e007: prepare (if not done yet) and train fold 0, detached in the background.
# Usage (env nnunet, from anywhere):  bash run.sh [gpu]        (default: the GPU with the most free memory)
#   resume an interrupted training:   EXTRA="--c" bash run.sh [gpu]
# Needs a whole GPU: ~120 GiB peak measured on an H200 (NOTES.md); refuses a GPU with < MIN_FREE_MIB free.
# Follow: tail -f train/logs/run_*.log  (then train/logs/prepare_*.log, train/logs/train_*_fold0.log)
# Stop:   pgrep -af "nnUNetv2_train 4 3d_fullres 0 -p nnUNetResEncUNetLWholeImagePlans"  then pkill -f the same
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
C="$(cd "$HERE/../code" && pwd)"
GPU=${1:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)}
MIN_FREE_MIB=${MIN_FREE_MIB:-130000}
command -v nnUNetv2_train >/dev/null || { echo "nnU-Net not found: conda activate nnunet" >&2; exit 1; }
FREE=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$FREE" -ge "$MIN_FREE_MIB" ] || { echo "GPU $GPU has $FREE MiB free (< $MIN_FREE_MIB): whole-image training needs a free GPU" >&2; exit 1; }

# fail now (not in the background) if config.yaml disagrees with the registry
( source "$C/env.sh" "$HERE" >/dev/null )

LOG_DIR="$HERE/train/logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_$(date +%Y-%m-%d_%H%M%S).log"
SPLIT="$HERE/train/nnUNet_preprocessed/Dataset004_nxb18/splits_final.json"

setsid nohup bash -c "
    set -euo pipefail
    echo \"\$(date '+%F %T') start (gpu $GPU, EXTRA='${EXTRA:-}')\"
    if [ -f '$SPLIT' ]; then echo 'preparation already done, skipped'
    else bash '$HERE/code/prepare.sh'; fi
    echo \"\$(date '+%F %T') training fold 0\"
    # 120 GiB of 140: without expandable segments the allocator fragments (OOM retries, 38-197 s/iteration)
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    EXTRA='${EXTRA:-}' bash '$C/02_train.sh' '$HERE' 0 '$GPU'
    echo \"\$(date '+%F %T') done\"
" > "$LOG" 2>&1 < /dev/null &
echo "e007 fold 0 -> GPU $GPU (pid $!, log $LOG)"
