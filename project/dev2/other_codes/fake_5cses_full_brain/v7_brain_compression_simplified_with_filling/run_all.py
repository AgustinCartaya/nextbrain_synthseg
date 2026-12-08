#!/usr/bin/env python
"""
run_all.py -- v7 brain compression (simplified) with medial gap filling, on the 5 NextBrain cases (one process per case).

    conda run -n nxb python run_all.py                          # all cases, default parameters
    conda run -n nxb python run_all.py --cases 1 4              # some cases
    conda run -n nxb python run_all.py --sigma-mm 40            # other compression parameters
    conda run -n nxb python run_all.py --fill-max-dist-mm 3 --fill-labels 7 50   # other filling parameters

Pipeline per case (see rotate_to_plane.py and compress_fill_and_mirror.py):
    steps 0-2  rotate_to_plane   find the cut plane and rotate the hemisphere so that the plane is x = k - 0.5
    step 3     compress          push the tissue beyond the plane back behind it                        (as v6)
    step 4     fill_gaps         fill short medial background gaps in front of the white matter        (new in v7)
    step 5     mirror            flip the filled hemisphere across the plane and merge the two halves   (as v6)
v6 = this pipeline without step 4 (../v6_brain_compression_simplified).

inputs   dev2/gt_labels_5_cases/03_labels_cleaning/data/outputs/labels/case-N.nii.gz  (1-3 right, 4-5 left hemisphere)
outputs  data/labels/case-N.nii.gz                 whole brain, closest canonical orientation (RAS), uint16
         data/steps/case-N_02_aligned.nii.gz       hemisphere rotated to the cut plane, nothing clipped (step 2)
         data/steps/case-N_03_compressed.nii.gz    hemisphere with the tissue beyond the plane pushed back (step 3)
         data/steps/case-N_04_filled.nii.gz        compressed hemisphere with the medial gaps filled (step 4)
         data/steps/case-N_04_fill_mask.nii.gz     1 on the voxels filled in step 4, hemisphere grid, uint8
         data/steps/case-N.json                    plane, compression and filling numbers
All images overlay the input in world space.

USED COMMAND:
    conda run -n nxb python run_all.py
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

import compress_fill_and_mirror as cm
import rotate_to_plane as rp

HERE = Path(__file__).resolve().parent
IN_DIR = rp.DEV2 / "gt_labels_5_cases/03_labels_cleaning/data/outputs/labels"
OUT_LABELS = HERE / "data/labels"
OUT_STEPS = HERE / "data/steps"
HEMI = {1: "right", 2: "right", 3: "right", 4: "left", 5: "left"}


def run_case(case, compression_mm, sigma_mm, fill_labels, fill_max_dist_mm):
    img = nib.load(IN_DIR / f"case-{case}.nii.gz")
    labels = np.asarray(img.dataobj).astype(np.uint16)
    pre = OUT_STEPS / f"case-{case}"

    aligned = rp.rotate_to_plane(labels, img.affine.copy(), HEMI[case], rp.label_classes())     # steps 0-2
    del labels
    rp.save(aligned["labels"], aligned["affine"], f"{pre}_02_aligned.nii.gz")

    compressed, info = cm.compress(aligned, compression_mm, sigma_mm)                            # step 3
    rp.save(compressed, aligned["affine"], f"{pre}_03_compressed.nii.gz")

    filled, fill_mask, fill_info = cm.fill_gaps(compressed, aligned, fill_labels, fill_max_dist_mm)  # step 4
    del compressed
    rp.save(filled, aligned["affine"], f"{pre}_04_filled.nii.gz")
    rp.save(fill_mask.astype(np.uint8), aligned["affine"], f"{pre}_04_fill_mask.nii.gz")

    whole, affine = cm.mirror(filled, aligned)                                                   # step 5
    out = nib.as_closest_canonical(nib.Nifti1Image(whole, affine))
    out.set_data_dtype(np.uint16)
    nib.save(out, OUT_LABELS / f"case-{case}.nii.gz")

    json.dump(dict(case=case, plane=aligned["info"], compression=info, filling=fill_info),
              open(f"{pre}.json", "w"), indent=2)
    filled_txt = ", ".join(f"label {v}: {mm3:.1f} mm3" for v, mm3 in fill_info["filled_mm3"].items())
    print(f"case-{case}: tilt {aligned['info']['tilt_deg']:.1f} deg, columns pushed {info['columns_pushed']}, "
          f"max push {info['push_max_mm']:.1f} mm, fold-clipped columns {info['columns_fold_clipped']}, "
          f"filled rows {fill_info['rows_filled']} ({filled_txt})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=sorted(HEMI), choices=sorted(HEMI))
    ap.add_argument("--compression-mm", type=float, default=cm.COMPRESSION_MM)
    ap.add_argument("--sigma-mm", type=float, default=cm.SIGMA_MM)
    ap.add_argument("--fill-labels", type=int, nargs="+", default=list(cm.FILL_LABELS),
                    help="labels whose medial gap is filled in step 4 (7 = WM, 50 = ventricles)")
    ap.add_argument("--fill-max-dist-mm", type=float, default=cm.FILL_MAX_DIST_MM,
                    help="step 4 fills only gaps shorter than this")
    ap.add_argument("--workers", type=int, default=5, help="parallel cases (each needs ~10 GB of RAM)")
    a = ap.parse_args()
    for d in (OUT_LABELS, OUT_STEPS):
        d.mkdir(parents=True, exist_ok=True)
    with Pool(min(a.workers, len(a.cases))) as p:
        p.starmap(run_case, [(c, a.compression_mm, a.sigma_mm, tuple(a.fill_labels), a.fill_max_dist_mm)
                             for c in a.cases])


if __name__ == "__main__":
    main()
