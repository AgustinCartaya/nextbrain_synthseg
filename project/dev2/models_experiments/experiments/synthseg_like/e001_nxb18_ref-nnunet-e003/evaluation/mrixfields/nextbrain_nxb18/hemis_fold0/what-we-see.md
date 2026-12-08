Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-01
from the executed notebook (3T only). Numbers of nnU-Net e003 from its hemis_fold0 evaluation.

## 1
- Mean Dice of the 16 structures: T1w 0.667, FLAIR 0.640, T2w 0.630 (nnU-Net e003: 0.664 / 0.637 / 0.629).
  T1w is the best and tightest (min 0.59); the three contrasts are within 0.04.
- `sub-P*` vs `sub-R*`: T1w 0.676 vs 0.666, T2w 0.658 vs 0.626 (`R` spreads down to 0.44), FLAIR 0.619 vs 0.643
  (the thick-slice FLAIR `P` scans are lower), as for nnU-Net.

## 1b
- Same accuracy as nnU-Net e003: mean difference +0.004 (T1w), +0.003 (FLAIR), +0.000 (T2w); per case within
  −0.023 / +0.027; this model is better on 124 / 163 T1w, 112 / 163 FLAIR and 80 / 162 T2w cases.
- The two models still differ on 4–6 % of the labeled voxels (agreement 0.955 T1w, 0.938 FLAIR, 0.941 T2w; min 0.82),
  mostly on label boundaries: differences that average out in the Dice.
- Per structure within ±0.03 (large structures ±0.006): better on white brainstem nuclei, gray hypothalamus, caudate,
  SN/STN/RN; worse on white hypothalamus (−0.03 / −0.04 on T2w / FLAIR) and cerebellar other on T2w (−0.03).

## 2
- Large structures agree well: WM 0.86–0.92, GM 0.83–0.86, cerebellum GM 0.84–0.91, caudate / putamen / pallidum
  0.79–0.86, thalamus 0.72–0.78. Volumes within ±20 % except pallidum on T1w (−23 %); GM +6 to +12 %.
- Same biases as nnU-Net: gray brainstem nuclei ~3.5 times NextBrain's volume (+252 to +260 %), white ones −26 to
  −29 %; hypothalamus too large (gray +34 to +43 %); SN/STN/RN +25 to +28 %.
- Small structures stay poor: cerebellar other ~0.2, hippocampal WM 0.23–0.41.

## 3
- Representative subject `sub-P0019` (T1w 0.683, FLAIR 0.630, T2w 0.646). The large structures follow NextBrain; the
  disagreement is concentrated on the cortex / CSF border, the brainstem and the small deep structures.

## 4
- The 16 structures together are 4–6 % larger than NextBrain (T1w +6.4 %, FLAIR +4.3 %, T2w +4.0 %).
- In the representative subject, 53–113 mL of tissue only in this model, all on NextBrain background (label 0), and
  60–88 % of it labeled GM: a thicker cortex / labeled sulcal CSF at the outer border.

## 5
- Predicted ventricles ~25 mL and CSF 140–205 mL per case (median); 4–8 % of the ventricles and 9–13 % of the CSF lie
  on NextBrain tissue.
- Ventricles on tissue are on forebrain WM (periventricular border, 74–90 %); CSF on tissue is on the cerebellar
  cortex (molecular / granular layers) and the temporal / occipital cortex.

## 6
- Brainstem: 5.5–8.9 mL of NextBrain white brainstem (mostly `pons`, also hindbrain WM and midbrain) is labeled gray
  brainstem nuclei, as nnU-Net does. About 2 mL more goes mainly to SN/STN/RN and WM.

## 7
- Caudate + accumbens +4 to +5 % volume (Dice 0.81–0.87). The extra voxels are on forebrain WM next to the caudate
  (45–74 %) and on NextBrain background (ventricle side); `sub-P0013` T2w (90th percentile) +16 %.

## 8
- Worst cases: the same `sub-R*` subjects in every contrast (R0342, R0370, R0393; T2w also R0411 at 0.44, R0345),
  with large volume errors (32–72 %).

## 9
- Dice grows with structure size; the structures below ~2.5 mL stay at or below ~0.68 (SN/STN/RN 0.58–0.68, gray
  hypothalamus 0.60–0.64, white hypothalamus 0.33–0.45, hippocampal WM 0.23–0.41, cerebellar other ~0.20).
- Volume correlation with NextBrain across subjects: r 0.55–0.80 for hippocampal WM, SN/STN/RN and gray hypothalamus,
  0.36–0.55 for white hypothalamus, and none for cerebellar other (r −0.26 to −0.05).
