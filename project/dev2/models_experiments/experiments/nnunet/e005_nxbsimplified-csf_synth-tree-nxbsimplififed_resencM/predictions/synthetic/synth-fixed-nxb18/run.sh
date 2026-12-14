#!/usr/bin/env bash
# synthetic / synth-fixed-nxb18 / fold0: fold 0 of e005 on case-0 (template 0 = case-1) images of
# nxb-5subj-csf/nxb18/v0 (the data of e004), to compare with e004's fold-0 validation predictions of the same
# images (e004/predictions/synthetic/synth-fixed-nxb18/fold0/<set>/ = links to its validation/).
#
#   e004/.../synth-fixed-nxb18/<set>.csv (img_path)   set: case-0_first-50 (first 50 case-0 ids, made by
#                                                     e004/.../synth-fixed-nxb18/make_csv_and_links.py)
#   -> _work/<set>/inputs/<id>_0000.nii.gz   symlink to img_path (0.4 mm = training spacing, no resampling)
#   -> fold0/<set>/<id>.nii.gz               nnUNetv2_predict, checkpoint_final, mirroring on
#
# Output = nnU-Net label INDICES of nxbsimplified-csf, like e004's validation/ and the GT
# labels/nxbsimplified-csf/ of the CSV. e004 (Dataset002) and e005 (Dataset003) label_space.json have the same
# index <-> raw value table (only two names differ), so indices are directly comparable.
#
# Usage (from anywhere; detaches itself):  bash run.sh      GPU=2 NPP=2 NPS=2 SETS="case-0_first-50"
# Re-running resumes (--continue_prediction). Log: logs/run_*.log (+ logs/<set>.log)
set -euo pipefail
V=$(cd "$(dirname "$0")" && pwd)
ME=$(cd "$V" && while [ ! -d registry ] && [ "$PWD" != / ]; do cd ..; done && pwd)   # models_experiments
EXP=$ME/experiments/nnunet/e005_nxbsimplified-csf_synth-tree-nxbsimplififed_resencM
CSV_DIR=$ME/experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/predictions/synthetic/synth-fixed-nxb18
CODE=$ME/experiments/nnunet/code
FOLD=0
GPU=${GPU:-2}
NPP=${NPP:-2}
NPS=${NPS:-2}
SETS=${SETS:-case-0_first-50}
W=$V/_work; LOGS=$V/logs
mkdir -p "$LOGS"

if [ -z "${_RUN_BG:-}" ]; then
    log="$LOGS/run_$(date +%Y%m%d_%H%M%S).log"
    _RUN_BG=1 GPU="$GPU" NPP="$NPP" NPS="$NPS" SETS="$SETS" setsid nohup bash "$0" "$@" > "$log" 2>&1 < /dev/null &
    echo "PID $! -> $log"; exit 0
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate nnunet
source "$CODE/env.sh" "$EXP"
CKPT=$nnUNet_results/$DATASET_NAME/${TRAINER}__${PLANS}__3d_fullres/fold_$FOLD/checkpoint_final.pth
[ -f "$CKPT" ] || { echo "no $CKPT" >&2; exit 1; }
read -ra S <<< "$SETS"
echo "model: $CKPT"; echo "sets: ${S[*]}  GPU: $GPU (NPP=$NPP NPS=$NPS)"; echo "start: $(date)"

rc=0
for set_ in "${S[@]}"; do
    csv=$CSV_DIR/$set_.csv; in=$W/$set_/inputs; out=$V/fold$FOLD/$set_
    mkdir -p "$in" "$out"
    tail -n +2 "$csv" | while IFS=, read -r id n img gt; do ln -sfn "$img" "$in/${id}_0000.nii.gz"; done
    echo "$set_: $(ls "$in" | wc -l) inputs -> $out (GPU $GPU)"
    CUDA_VISIBLE_DEVICES=$GPU nnUNetv2_predict -i "$in" -o "$out" \
        -d "$DATASET_ID" -c 3d_fullres -p "$PLANS" -tr "$TRAINER" -f "$FOLD" -chk checkpoint_final.pth \
        -npp "$NPP" -nps "$NPS" --continue_prediction > "$LOGS/$set_.log" 2>&1 || rc=1
    echo "$set_: $(ls "$out"/*.nii.gz | wc -l) / $(( $(wc -l < "$csv") - 1 )) predictions"
done
echo "all done (rc=$rc): $(date)"; exit $rc
