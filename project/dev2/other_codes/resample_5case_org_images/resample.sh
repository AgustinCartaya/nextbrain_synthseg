#!/bin/bash
# Resample original NextBrain MRIs to the 0.2mm label grids (header-based, trilinear).
set -e
IMG=/home/agustin/phd/synthseg_nextbrain/project/nextbrain_atlas_files/registered_images
TARG=/home/agustin/phd/synthseg_nextbrain/project/dev2/gt_labels_5_cases/01_labels_creation_from_histology/data/outputs/adria/recon_holes_0.2mm_improved
OUT=/home/agustin/phd/synthseg_nextbrain/project/dev2/other_codes/resample_5case_org_images/data/outputs
mkdir -p "$OUT"
declare -A SUBJ=([1]=P57-16 [2]=P41-16 [3]=P58-16 [4]=P85-18 [5]=EX9-19)
for c in 1 2 3 4 5; do
  mri_vol2vol \
    --mov  "$IMG/NextBrain-Case-$c/${SUBJ[$c]}/mri_rotated/mri.nii.gz" \
    --targ "$TARG/case-$c.nii.gz" \
    --regheader --interp trilin \
    --o    "$OUT/case-$c.nii.gz" > "$OUT/case-$c.log" 2>&1 &
done
wait
echo done
