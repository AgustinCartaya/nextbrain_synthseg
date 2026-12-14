"""hemis_fold0 (raw nxbsimplified-csf) -> nxb18 (0..18), with the ventricles put back.

    ../hemis_fold0/<contrast>/<field>/<case>.nii.gz  ->  <contrast>/<field>/<case>.nii.gz (uint8)

Uses dev2/libraries/nxb_mappings/nxb_label_mapping.map_segmentation(seg, mappings/nextbrain_to_nxb18.yaml)
(the library moved on 2026-12-02 and its "nxb18" preset is now commented out, so the YAML is given by path;
with a path no "simplify" step is run, so raw 50 maps directly to 17). The old preset first "simplifies" the segmentation with mapping/labels_to_remove.yaml, which lists the
ventricles (raw 50) with fill value 0: every predicted ventricle voxel becomes background. So after
mapping, the voxels predicted as raw 50 are set back to 17 (ventricles). CSF (raw 24 -> 18) is kept by
the preset (checked; the script still asserts it). Checked on 5 training cases (2026-12-02): this equals
the official data/.../labels/nxb18 up to ~0.004 % boundary voxels.
Writes mapping.csv: per case, voxels restored to 17, voxels of 18, labels present.

    python map_nxb18.py [--workers 16]      (env nxb; skips existing outputs)
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "hemis_fold0"
ME = next(p for p in HERE.parents if (p / "registry").is_dir())
LIB = ME.parent / "libraries" / "nxb_mappings"
sys.path.insert(0, str(LIB))
from nxb_label_mapping import map_segmentation  # noqa: E402

NXB18_YAML = LIB / "mappings" / "nextbrain_to_nxb18.yaml"

VENTRICLES_RAW, CSF_RAW, VENTRICLES, CSF = 50, 24, 17, 18


def one(src):
    rel = src.relative_to(SRC)
    dst = HERE / rel
    img = nib.load(src)
    raw = np.asanyarray(img.dataobj).astype(np.int64)
    out = map_segmentation(raw, str(NXB18_YAML), zooms=img.header.get_zooms()[:3])
    unmapped = int(((raw > 0) & (out == 0)).sum())
    assert unmapped == 0, f"{rel}: {unmapped} foreground voxels mapped to background"
    lost_vent = int(((raw == VENTRICLES_RAW) & (out != VENTRICLES)).sum())
    out[raw == VENTRICLES_RAW] = VENTRICLES
    lost_csf = int(((raw == CSF_RAW) & (out != CSF)).sum())
    assert lost_csf == 0, f"{rel}: {lost_csf} CSF voxels not mapped to {CSF}"
    assert out.min() >= 0 and out.max() <= 18, f"{rel}: labels {out.min()}..{out.max()}"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        o = nib.Nifti1Image(out.astype(np.uint8), img.affine, img.header)
        o.set_data_dtype(np.uint8)
        o.header.set_slope_inter(1, 0)
        nib.save(o, dst)
    return dict(contrast=rel.parts[0], field=rel.parts[1], case=src.name[:-7],
                ventricle_voxels_restored=lost_vent, ventricle_voxels=int((out == VENTRICLES).sum()),
                csf_voxels=int((out == CSF).sum()), labels=" ".join(map(str, np.unique(out))))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    files = sorted(f for f in SRC.glob("*/*/*.nii.gz") if not f.relative_to(SRC).parts[0].startswith("_"))
    print(f"{len(files)} predictions in {SRC}")
    with Pool(a.workers) as pool:
        rows = pool.map(one, files, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "mapping.csv", index=False)
    print(df.groupby(["contrast", "field"])[["ventricle_voxels_restored", "ventricle_voxels", "csf_voxels"]].mean().round(0))
    print(f"done: {len(df)} cases -> {HERE}")


if __name__ == "__main__":
    main()
