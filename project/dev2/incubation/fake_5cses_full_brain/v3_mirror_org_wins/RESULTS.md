# v01 mirror, original wins — results (2026-12-05)

## Method (mirror_left_wins.py)
1. Cut plane: same RANSAC estimator as v00 (non-cortical first-tissue voxels on the medial side).
2. The input grid is padded (same axes, integer shift), so the **original hemisphere is copied voxel by voxel**:
   no resampling, no clipping.
3. The contralateral half is the **reflection** of the input across the plane, resampled with a
   **one-hot trilinear vote** (argmax of the linearly interpolated one-hot channels, background included).
4. Merge: lateral side = original only; contralateral side = original where it has tissue (midline
   structures crossing the plane), mirrored copy elsewhere.

Commands: `conda run -n nxb python run_all.py --steps` (~4 min), then `conda run -n nxb python compare.py` (~6 min).

Outputs: `data/outputs/labels/case-N.nii.gz` (whole brain, same orientation as the input, uint16),
`data/outputs/steps/case-N_03_mirrored_copy.nii.gz`, `data/outputs/steps/case-N_plane.json`,
`data/outputs/compare/{summary,per_label}.csv`.

Plane tilt with respect to the voxel x axis: 4.8 / 3.9 / 6.2 / 1.8 / 4.1 deg (cases 1–5).

## v00 vs v01: what is kept of the real hemisphere
`kept` = fraction of a label's input voxels that keep that label at the same world position in the output.

| case | tissue voxels kept v00 | v01 | labels missing v00 | v01 | labels kept <90% v00 | v01 | labels kept <50% v00 | v01 |
|---|---|---|---|---|---|---|---|---|
| 1 | 99.67% | 100% | 0 | 0 | 21 | 0 | 5 | 0 |
| 2 | 99.51% | 100% | 1 | 0 | 36 | 0 | 10 | 0 |
| 3 | 99.27% | 100% | 5 | 0 | 49 | 0 | 16 | 0 |
| 4 | 99.60% | 100% | 0 | 0 | 44 | 0 | 12 | 0 |
| 5 | 99.77% | 100% | 0 | 0 | 6 | 0 | 0 | 0 |

The total voxel loss in v00 is small (<1%), but it is concentrated in **midline deep gray matter and brainstem
labels** (e.g. 227, 150, 207, 307 and 470 disappear completely in case 3; 306, 245, 298 and 843 keep <10%).
These are the medial thalamic / hypothalamic nuclei that lie on the cut face and are clipped by the plane.
v01 keeps 100% of every label by construction.

## One-hot vs nearest neighbour for the reflection (honest finding)
Measured by reflecting the input twice (back onto itself) and computing the per-label Dice with the input:

| case | median Dice NN | median Dice one-hot | labels Dice<0.8 NN | one-hot |
|---|---|---|---|---|
| 1 | 0.985 | 0.969 | 0 | 5 |
| 2 | 0.983 | 0.968 | 0 | 6 |
| 3 | 0.980 | 0.967 | 0 | 2 |
| 4 | 0.995 | 0.977 | 0 | 5 |
| 5 | 0.987 | 0.971 | 0 | 2 |

Single reflection, case 3 (label volume of the mirrored copy / input): NN median |error| 0.15%, min 0.91;
one-hot median |error| 0.62%, min 0.78. No label is lost with either sampler.

**For a rigid reflection at 0.2 mm, nearest neighbour is better than one-hot.** A reflection does not change
the voxel size, so NN maps the voxels almost one to one (only a few are duplicated or dropped). The one-hot
argmax behaves like a small mode filter: it erodes very small labels (5–170 voxels, brainstem 464/535/693) and
thin cortical ribbons (405, 365). One-hot interpolation helps when you downsample or change the voxel size,
not here.

Recommendation: keep the v01 structure (original untouched, reflection only for the new half) and switch the
sampler to NN (`mirror(..., sampler=nn_sample)`), which is a one-line change.

## Known limitations
- Seam gaps where the cut surface is lateral to the plane are not filled (as v00).
- With an oblique cut, the midline is slightly asymmetric: the original's overhang is real data and wins.
