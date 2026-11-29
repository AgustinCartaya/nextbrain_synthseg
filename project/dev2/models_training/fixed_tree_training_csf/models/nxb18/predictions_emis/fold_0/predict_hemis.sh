#!/usr/bin/env bash
# Step 2: segment every hemisphere image (output of images_emis/split_all.sh) with nxb18, fold 0 only
# (3d_fullres, ResEnc M, checkpoint_final, test-time mirroring on, no postprocessing).
#
#   fixed_tree_training/data_shared/test/mrixfields/images_emis/<contrast>/<field>/<case>/<case>_0000.{left,right}.nii.gz
#   -> _inputs/<contrast>/<field>/<case>_{left,right}_0000.nii.gz      (symlinks, nnU-Net naming)
#   -> splited_images/<contrast>/<field>/<case>_{left,right}.nii.gz    (labels 0..18; for nxb18 the
#                                                                       nnU-Net indices are the raw values)
# Only cases with both hemispheres already split are linked, so it can be re-run after more splits.
#
# Usage (runs in the background, survives closing the terminal):
#   bash predict_hemis.sh              # GPUs 1 2 3, one worker per GPU
#   bash predict_hemis.sh "1 3"
#   NPP=2 NPS=2 bash predict_hemis.sh  # fewer CPU workers per GPU (default 4 + 4)
# Follow: tail -f logs/predict_*.log logs/gpu*.log
# Stop:   pkill -f "predictions_emis/fold_0/predict_hemis.sh"; pkill -f "nnUNetv2_predict -i .*predictions_emis/fold_0"
# Resume: run the same command again (finished cases are skipped, --continue_prediction).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)                                    # .../nxb18/predictions_emis/fold_0
MODELS=$(cd "$HERE/../../.." && pwd)                                    # fixed_tree_training_csf/models
EMIS=/home/agustin/phd/synthseg_nextbrain/project/dev2/models_training/fixed_tree_training/data_shared/test/mrixfields/images_emis
INP=$HERE/_inputs
OUT=$HERE/splited_images
LOGS=$HERE/logs
mkdir -p "$LOGS"

if [ -z "${_PRED_BG:-}" ]; then
    log="$LOGS/predict_$(date +%Y%m%d_%H%M%S).log"
    _PRED_BG=1 setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"
    exit 0
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
# nnU-Net folders of nxb18 (only read: the trained model in nnUNet_results)
export nnUNet_raw=$MODELS/nxb18/nnUNet_raw
export nnUNet_preprocessed=$MODELS/nxb18/nnUNet_preprocessed
export nnUNet_results=$MODELS/nxb18/nnUNet_results
DATASET_ID=102 PLANS=nnUNetResEncUNetMPlans TRAINER=nnUNetTrainer FOLD=0
read -ra GPUS <<< "${1:-1 2 3}"
NPP=${NPP:-4}
NPS=${NPS:-4}

# ---- 0. nnU-Net input folders: symlinks to the split hemispheres
n_link=0
while IFS= read -r left; do
    case_dir=$(dirname "$left"); case=$(basename "$case_dir"); rel=$(dirname "${case_dir#$EMIS/}")   # <contrast>/<field>
    right=$case_dir/${case}_0000.right.nii.gz
    [ -s "$left" ] && [ -s "$right" ] || continue
    mkdir -p "$INP/$rel"
    ln -sfn "$left"  "$INP/$rel/${case}_left_0000.nii.gz"
    ln -sfn "$right" "$INP/$rel/${case}_right_0000.nii.gz"
    n_link=$((n_link + 1))
done < <(find "$EMIS" -mindepth 4 -maxdepth 4 -name '*_0000.left.nii.gz' | sort)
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
echo "finished: $(date). Next: bash merge_hemis.sh"
