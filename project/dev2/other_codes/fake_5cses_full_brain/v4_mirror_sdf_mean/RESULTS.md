# v4 mirror, SDF mean at the midline — results (2026-12-05)

## Why
In v3 (mirror, original wins) the tissue that crosses the plane is pasted on the other side with no
counterpart, which gives a one-sided, unnatural growth around the diencephalon. Measured on the inputs: the
deep gray matter cut surface lies from -2.7 to +3.3 mm (10–90%) around the plane (case 5: +1 to +7 mm), the plane
being set mostly by brainstem / white matter; 0.7–2.4 cm3 of tissue crosses the plane in the diencephalon region.

## Method (mirror_sdf_mean.py)
1. Plane: same RANSAC fit as v2/v3 (same planes).
2. Output grid: same as v3 (outputs overlay voxel by voxel).
3. Mirror: reflection, **nearest neighbour** (v3 showed it damages small labels less than one-hot;
   `--sampler onehot` gives the v3 behaviour).
4. Blend: s >= 3 mm lateral: original, untouched. s <= -3 mm: mirror. |s| < 3 mm: weighted mean of the signed
   distance maps of original and mirror, w = 0.5 + s/6 (tissue mask and per label, label = smallest mean
   distance). Since w(-s) = 1 - w(s) the band is symmetric across the plane.
5. Protection: the mean erases labels whose original and mirrored copies do not overlap (small nuclei
   near the plane, midline nuclei lying entirely beyond it). A label keeping < 50% of its expected band
   volume is pasted back from both copies (still symmetric). 2 / 14 / 15 / 13 / 2 labels per case
   (list in `data/outputs/steps/case-N_plane.json`).

Commands: `conda run -n nxb python run_all.py --steps` (~1 min per case), `conda run -n nxb python compare.py`.

## v3 vs v4
| case | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| midline symmetry v3 (\|s\| < 5 mm) | 0.966 | 0.950 | 0.936 | 0.950 | 0.972 |
| midline symmetry v4 | **0.988** | **0.989** | **0.985** | **0.993** | **0.987** |
| original kept, lateral of band (v3 = v4) | 1 | 1 | 1 | 1 | 1 |
| original kept inside the band, v4 (v3 = 1) | 0.84 | 0.87 | 0.85 | 0.87 | 0.78 |
| original kept beyond the band, v4 (37–733 mm3) | 0.85 | 0.30 | 0.49 | 0.38 | 0.19 |
| labels missing v3 / v4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Symmetry = fraction of tissue voxels within 5 mm of the plane whose label equals the label at the mirrored
position. Per-label volumes: `data/outputs/compare/per_label.csv`. QC: `data/outputs/compare/qc/case-N.png`
(v3 top, v4 bottom; coronal at the diencephalon -5/0/+5 mm and axial; dashed line = plane).

## Observations
- The one-sided structures crossing the midline in v3 (e.g. case 3, coronal +5 mm) become symmetric.
- The price: about 13–22% of the original voxels inside the ±3 mm band change label (boundaries move halfway
  towards the mirror), and the original tissue more than 3 mm beyond the plane is replaced by the mirror.
- Small new background pockets can appear exactly on the plane (case 3 coronal -5 / 0 mm), where the original
  and the mirror tissue do not overlap; the mean then leaves a gap (3rd-ventricle-like).
- The band width (`--band-mm`) is the main knob: narrower keeps more of the original, wider gives a smoother
  midline.
