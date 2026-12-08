#!/usr/bin/env bash
# Resample the SuperSynth segmentation of each case to the space of its GT labels.
# Run after segment_nextbrain.sh.
set -euo pipefail

TARG_ROOT="/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/01_labels_creation_from_histology/data/outputs/adria/recon_holes_0.2mm_improved"
OUT_ROOT="/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/02_add_ventricles/segment_real_mri/data/outputs"

for c in 1 2 3 4 5; do
    mov="${OUT_ROOT}/case-${c}/SuperSynth/segmentation.mgz"
    targ="${TARG_ROOT}/case-${c}.nii.gz"
    out="${OUT_ROOT}/case-${c}/SuperSynth/segmentation_resampled.nii.gz"

    for f in "$mov" "$targ"; do
        if [[ ! -f "$f" ]]; then
            echo "[case-${c}] missing: $f -- skipping" >&2
            continue 2
        fi
    done

    echo "[case-${c}] $mov -> $out"
    mri_vol2vol \
        --mov "$mov" \
        --targ "$targ" \
        --regheader --interp nearest \
        --o "$out"
done

echo "Done."
