#!/usr/bin/env bash
# Segment the NextBrain atlas real MRIs (cases 1-5) with mri_histo_atlas_segment_fireants.
# Usage: bash segment_nextbrain.sh [device]   (default device: cuda:3)
set -euo pipefail

DEVICE="${1:-cuda:3}"

IMG_ROOT="/home/agustin/phd/synthseg_nextbrain/project/nextbrain_atlas_files/registered_images"
OUT_ROOT="/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/02_add_ventricles/segment_real_mri/data/outputs"

declare -A SUBJ=( [1]="P57-16" [2]="P41-16" [3]="P58-16" [4]="P85-18" [5]="EX9-19" )
declare -A HEMI=( [1]="right"  [2]="right"  [3]="right"  [4]="left"   [5]="left" )

for c in 1 2 3 4 5; do
    img="${IMG_ROOT}/NextBrain-Case-${c}/${SUBJ[$c]}/mri_rotated/mri.nii.gz"
    out="${OUT_ROOT}/case-${c}/"

    if [[ ! -f "$img" ]]; then
        echo "[case-${c}] image not found: $img -- skipping" >&2
        continue
    fi
    mkdir -p "$out"

    echo "[case-${c}] ${SUBJ[$c]} (${HEMI[$c]} hemi) -> $out"
    mri_histo_atlas_segment_fireants \
        --i "$img" \
        --o "$out" \
        --device "$DEVICE" \
        --side "${HEMI[$c]}" \
        --mode exvivo \
        --skip_bf
done

echo "Done."
