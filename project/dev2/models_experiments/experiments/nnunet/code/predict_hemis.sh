#!/usr/bin/env bash
# Hemisphere pipeline, step 2: segment every hemisphere image (made by
# data/real/mrixfields/images/hemis/split_all.sh) with one fold of an experiment
# (checkpoint_final, test-time mirroring on, no postprocessing).
#
#   data/real/mrixfields/images/hemis/<contrast>/<field>/<case>/<case>_0000.{left,right}.nii.gz
#   -> <V>/_work/inputs/<contrast>/<field>/<case>_{left,right}_0000.nii.gz   (relative symlinks, nnU-Net naming)
#   -> <V>/_work/split_preds/<contrast>/<field>/<case>_{left,right}.nii.gz   (nnU-Net label indices)
#   with <V> = <exp>/predictions/mrixfields/hemis_fold<FOLD>
# The label indices must be the raw label values (true for nxb16 / nxb18; checked below), because
# the merged result (merge_hemis.sh) is used as the final segmentation.
# Only cases with both hemispheres already split are linked, so it can be re-run after more splits.
#
# Usage (runs in the background, survives closing the terminal):
#   bash predict_hemis.sh <exp>              # fold 0, GPUs 0 1 2 3, one worker per GPU
#   bash predict_hemis.sh <exp> "1 3"
#   FOLD=2 bash predict_hemis.sh <exp>       # another fold -> hemis_fold2
#   NPP=2 NPS=2 bash predict_hemis.sh <exp>  # fewer CPU workers per GPU (default 4 + 4)
# Follow: tail -f <V>/logs/predict_*.log <V>/logs/gpu*.log
# Stop:   pkill -f "predict_hemis.sh"; pkill -f "nnUNetv2_predict -i .*_work/inputs"
# Resume: run the same command again (finished cases are skipped, --continue_prediction).
# Before the reorganization (2026-11-26): models/<net>/predictions_emis/fold_0/predict_hemis.sh.
set -euo pipefail
CODE=$(cd "$(dirname "$0")" && pwd)
EXP_ARG=${1:?"usage: bash predict_hemis.sh <exp> [gpus]"}; shift
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
source "$CODE/env.sh" "$EXP_ARG"           # nnU-Net folders of the experiment (only read: nnUNet_results)
FOLD=${FOLD:-0}
V=${V:-$EXP_DIR/predictions/mrixfields/hemis_fold$FOLD}
EMIS=${EMIS:-$ME_ROOT/data/real/mrixfields/images/hemis}
INP=$V/_work/inputs
OUT=$V/_work/split_preds
LOGS=$V/logs
mkdir -p "$LOGS"

if [ -z "${_PRED_BG:-}" ]; then
    log="$LOGS/predict_$(date +%Y%m%d_%H%M%S).log"
    _PRED_BG=1 FOLD="$FOLD" V="$V" EMIS="$EMIS" setsid nohup bash "$0" "$EXP_ARG" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"
    exit 0
fi

python - "$nnUNet_raw/$DATASET_NAME/label_space.json" <<'PYEOF'
import json, sys
v = json.load(open(sys.argv[1]))["values"]
sys.exit(0 if v == list(range(len(v))) else f"{sys.argv[1]}: label indices are not the raw values; "
         "the hemisphere pipeline does not map them (add map_labels.py after merge_hemis.sh)")
PYEOF
read -ra GPUS <<< "${1:-0 1 2 3}"
NPP=${NPP:-4}
NPS=${NPS:-4}

# ---- 0. nnU-Net input folders: symlinks to the split hemispheres
n_link=0
while IFS= read -r left; do
    case_dir=$(dirname "$left"); case=$(basename "$case_dir"); rel=$(dirname "${case_dir#$EMIS/}")   # <contrast>/<field>
    right=$case_dir/${case}_0000.right.nii.gz
    [ -s "$left" ] && [ -s "$right" ] || continue
    mkdir -p "$INP/$rel"
    ln -sfnr "$left"  "$INP/$rel/${case}_left_0000.nii.gz"
    ln -sfnr "$right" "$INP/$rel/${case}_right_0000.nii.gz"
    n_link=$((n_link + 1))
done < <(find "$EMIS" -mindepth 4 -maxdepth 4 -name '*_0000.left.nii.gz' | sort)
[ "$n_link" -gt 0 ] || { echo "no case with both hemispheres under $EMIS" >&2; exit 1; }
mapfile -t DIRS < <(cd "$INP" && find -L . -name '*_0000.nii.gz' -printf '%h\n' | sed 's|^\./||' | sort -u)
echo "model:   $nnUNet_results (Dataset $DATASET_ID, $TRAINER, $PLANS, 3d_fullres, fold $FOLD)"
echo "input:   $INP ($n_link cases = $((2 * n_link)) hemispheres)"
echo "output:  $OUT"
echo "GPUs:    ${GPUS[*]}   (NPP=$NPP NPS=$NPS per GPU)"
for d in "${DIRS[@]}"; do echo "  $d: $(ls "$INP/$d" | wc -l) hemispheres"; done
echo "start:   $(date)"

# ---- 1. prediction, one worker per GPU, each one part of every folder
for k in "${!GPUS[@]}"; do
    g=${GPUS[$k]}
    (
        for d in "${DIRS[@]}"; do
            echo "=== $(date +%H:%M:%S) $d (part $k/${#GPUS[@]}, GPU $g)"
            CUDA_VISIBLE_DEVICES=$g nnUNetv2_predict -i "$INP/$d" -o "$OUT/$d" \
                -d "$DATASET_ID" -c 3d_fullres -p "$PLANS" -tr "$TRAINER" -f "$FOLD" \
                -num_parts ${#GPUS[@]} -part_id "$k" -npp "$NPP" -nps "$NPS" --continue_prediction
        done
        echo "=== $(date +%H:%M:%S) worker $k done"
    ) > "$LOGS/gpu${g}_part${k}.log" 2>&1 &
    echo "worker $k on GPU $g: pid $!"
done
wait

missing=0
for d in "${DIRS[@]}"; do
    n=$(find "$OUT/$d" -maxdepth 1 -name '*.nii.gz' 2>/dev/null | wc -l)
    echo "  $d: $n / $(ls "$INP/$d" | wc -l) predicted"
    [ "$n" -eq "$(ls "$INP/$d" | wc -l)" ] || missing=1
done
[ $missing -eq 0 ] || { echo "some hemispheres are missing (see logs/gpu*.log): run the same command again" >&2; exit 1; }
echo "finished: $(date). Next: bash merge_hemis.sh $EXP_ID"
