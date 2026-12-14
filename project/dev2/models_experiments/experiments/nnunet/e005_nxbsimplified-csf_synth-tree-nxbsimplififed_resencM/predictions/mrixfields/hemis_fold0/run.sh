#!/usr/bin/env bash
# hemis_fold0 of e005 (MRIxFields 7T only): fold 0 on each hemisphere, merged, in RAW nxbsimplified-csf values.
#
# Same steps as code/run_hemis.sh (predict_hemis.sh + merge_hemis.sh, used for e003 hemis_fold0), written here
# because (1) code/predict_hemis.sh refuses label spaces whose nnU-Net indices are not the raw values
# (nxbsimplified-csf: 233 indices -> raw NextBrain ids), (2) only 7T is wanted, (3) code/ is read-only for
# this task. Candidate to move into code/ (a FIELDS option + a map_labels step in predict_hemis.sh).
#
#   data/real/mrixfields/images/hemis/<contrast>/7T/<case>/<case>_0000.{left,right}.nii.gz
#   -> _work/inputs/<contrast>/7T/<case>_{left,right}_0000.nii.gz     relative symlinks (nnU-Net naming)
#   -> _work/split_preds/<contrast>/7T/<case>_{left,right}.nii.gz     nnUNetv2_predict, checkpoint_final,
#                                                                     mirroring on, no postprocessing (indices)
#   -> _work/merged_idx/<contrast>/7T/<case>.nii.gz                   merge_emis.py (left wins if both non-zero)
#   -> <contrast>/7T/<case>.nii.gz                                    code/map_labels.py: indices -> raw values
#
# Usage (from anywhere; detaches itself; resumes: finished cases are skipped):
#   bash run.sh                     # GPU 3
#   GPUS="2" NPP=2 NPS=1 bash run.sh
# NPS = export workers per GPU. 233 classes: ~50 GB of probabilities per hemisphere in export -> keep it small.
# Log: logs/run_*.log (+ logs/gpu*_part*.log, logs/merge.log, logs/map.log)
set -euo pipefail
V=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$V" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
CODE=$ME/experiments/nnunet/code
MERGE=$ME/../libraries/hemispheres/merge_hemis.py   # was new_nextbrain_utils/merge_emis.py (identical, moved 2026-12-02)
EMIS=$ME/data/real/mrixfields/images/hemis
FIELD=7T
FOLD=0
GPUS=${GPUS:-3}
NPP=${NPP:-2}
NPS=${NPS:-1}
JOBS=${JOBS:-16}
INP=$V/_work/inputs; OUT=$V/_work/split_preds; MIDX=$V/_work/merged_idx; LOGS=$V/logs
mkdir -p "$LOGS"

if [ -z "${_RUN_BG:-}" ]; then
    log="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 GPUS="$GPUS" NPP="$NPP" NPS="$NPS" JOBS="$JOBS" setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
source "$CODE/env.sh" "$EXP"
LABEL_SPACE=$nnUNet_raw/$DATASET_NAME/label_space.json
CKPT=$nnUNet_results/$DATASET_NAME/${TRAINER}__${PLANS}__3d_fullres/fold_$FOLD/checkpoint_final.pth
[ -f "$CKPT" ] || { echo "no $CKPT: training not finished" >&2; exit 1; }

# ---- 0. inputs (7T only)
n_link=0
while IFS= read -r left; do
    case_dir=$(dirname "$left"); case=$(basename "$case_dir"); rel=$(dirname "${case_dir#$EMIS/}")   # <contrast>/7T
    right=$case_dir/${case}_0000.right.nii.gz
    [ -s "$left" ] && [ -s "$right" ] || continue
    mkdir -p "$INP/$rel"
    ln -sfnr "$left"  "$INP/$rel/${case}_left_0000.nii.gz"
    ln -sfnr "$right" "$INP/$rel/${case}_right_0000.nii.gz"
    n_link=$((n_link + 1))
done < <(find "$EMIS" -mindepth 4 -maxdepth 4 -path "*/$FIELD/*" -name '*_0000.left.nii.gz' | sort)
mapfile -t DIRS < <(cd "$INP" && find -L . -name '*_0000.nii.gz' -printf '%h\n' | sed 's|^\./||' | sort -u)
read -ra G <<< "$GPUS"
echo "model:  $CKPT"
echo "input:  $INP ($n_link cases = $((2 * n_link)) hemispheres): ${DIRS[*]}"
echo "GPUs:   ${G[*]} (NPP=$NPP NPS=$NPS per GPU)"
echo "start:  $(date)"

# ---- 1. predict (indices), one worker per GPU, each a part of every folder
for k in "${!G[@]}"; do
    g=${G[$k]}
    (
        for d in "${DIRS[@]}"; do
            echo "=== $(date +%F_%T) $d (part $k/${#G[@]}, GPU $g)"
            CUDA_VISIBLE_DEVICES=$g nnUNetv2_predict -i "$INP/$d" -o "$OUT/$d" \
                -d "$DATASET_ID" -c 3d_fullres -p "$PLANS" -tr "$TRAINER" -f "$FOLD" \
                -num_parts ${#G[@]} -part_id "$k" -npp "$NPP" -nps "$NPS" --continue_prediction
        done
        echo "=== $(date +%F_%T) worker $k done"
    ) > "$LOGS/gpu${g}_part${k}.log" 2>&1 &
    echo "worker $k on GPU $g: pid $!"
done
wait
missing=0
for d in "${DIRS[@]}"; do
    n=$(find "$OUT/$d" -maxdepth 1 -name '*.nii.gz' 2>/dev/null | wc -l); m=$(ls "$INP/$d" | wc -l)
    echo "  $d: $n / $m hemispheres predicted"; [ "$n" -eq "$m" ] || missing=1
done
[ $missing -eq 0 ] || { echo "some hemispheres are missing (see logs/gpu*.log): run again" >&2; exit 1; }
echo "prediction done: $(date)"

# ---- 2. merge left + right (indices)
conda activate nxb
find "$OUT" -name '*_left.nii.gz' | sort | while IFS= read -r l; do
    r=${l%_left.nii.gz}_right.nii.gz; rel=${l#$OUT/}; o=$MIDX/${rel%_left.nii.gz}.nii.gz
    [ -s "$r" ] || { echo "MISSING right hemisphere: $r" >&2; continue; }
    [ -s "$o" ] && continue
    mkdir -p "$(dirname "$o")"
    printf '%s\0%s\0%s\0' "$l" "$r" "$o"
done | xargs -0 -r -n 3 -P "$JOBS" sh -c 'python "$0" --l "$1" --r "$2" --o "$3"' "$MERGE" > "$LOGS/merge.log" 2>&1
echo "merge done: $(find "$MIDX" -name '*.nii.gz' | wc -l) cases ($(date))"

# ---- 3. indices -> raw nxbsimplified-csf values (final predictions)
for d in "${DIRS[@]}"; do
    python "$CODE/map_labels.py" --input "$MIDX/$d" --output "$V/$d" --label_space "$LABEL_SPACE" &
done > "$LOGS/map.log" 2>&1
wait
cat "$LOGS/map.log"
for d in "${DIRS[@]}"; do echo "  $d: $(ls "$V/$d"/*.nii.gz | wc -l) final predictions"; done
echo "all done: $(date)"
