#!/usr/bin/env python3
"""Steps 1-2 of TODO.txt (synth-fixed-nxb18 = the data e004 was trained on).

1. case-0_first-50.csv: the first 50 images (sorted by id) of nxb-5subj-csf/nxb18/v0 generated from template 0
   (= case-1, held out by fold 0; read from meta/plans/<id>.json plan.template).
   Columns: image_id, nb_visible_tissues (= len(plan.tree.class_names), as in the synth-tree-nxbsimplified CSVs),
   img_path (images/), gt_nxbsimplififed_path (labels/nxbsimplified-csf/).
   Checks that every image is already predicted in e004's fold-0 validation/.
2. fold0/case-0_first-50/<id>.nii.gz: relative symlinks to those validation predictions.

Usage: python make_csv_and_links.py
"""
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parents[5]                                    # models_experiments
assert (ME / "data/synthetic").is_dir(), ME
DATA = ME / "data/synthetic/nxb-5subj-csf/nxb18/v0"
VAL = (ME / "experiments/nnunet/e004_nxbsimplified-csf_synth-fixed-nxb18_resencM/train/nnUNet_results"
       / "Dataset002_nxbsimplified-csf/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/fold_0/validation")
CASE, N, SET = 0, 50, "case-0_first-50"

rows = []
for img in sorted((DATA / "images").glob("synth_*.nii.gz")):
    iid = img.name[:-len(".nii.gz")]
    plan = json.loads((DATA / "meta/plans" / f"{iid}.json").read_text())["plan"]
    if plan["template"] != CASE:
        continue
    gt = DATA / "labels/nxbsimplified-csf" / img.name
    assert gt.exists(), gt
    rows.append(dict(image_id=iid, nb_visible_tissues=len(plan["tree"]["class_names"]),
                     img_path=str(img), gt_nxbsimplififed_path=str(gt)))
    if len(rows) == N:
        break
assert len(rows) == N, len(rows)

out_csv = HERE / f"{SET}.csv"
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{out_csv}: {len(rows)} images ({rows[0]['image_id']} .. {rows[-1]['image_id']}), "
      f"nb_visible_tissues {sorted({r['nb_visible_tissues'] for r in rows})}")

missing = [r["image_id"] for r in rows if not (VAL / f"{r['image_id']}.nii.gz").exists()]
if missing:
    sys.exit(f"{len(missing)} not predicted in {VAL}: {missing}")
print(f"all {len(rows)} predicted in e004 fold-0 validation/")

link_dir = HERE / "fold0" / SET
link_dir.mkdir(parents=True, exist_ok=True)
for r in rows:
    dst = link_dir / f"{r['image_id']}.nii.gz"
    tgt = os.path.relpath(VAL / dst.name, link_dir)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(tgt)
assert all((link_dir / f"{r['image_id']}.nii.gz").resolve().exists() for r in rows)
print(f"{link_dir}: {len(rows)} links -> validation/")
