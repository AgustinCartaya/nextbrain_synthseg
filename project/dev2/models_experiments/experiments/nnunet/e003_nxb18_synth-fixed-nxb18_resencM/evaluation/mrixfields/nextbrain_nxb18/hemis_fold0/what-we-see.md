Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-11-26
from the executed notebook. The comparison with complete_ens5 is in ../_comparisons/hemis_fold0_vs_complete_ens5/.

## 1
- Mean Dice of the 16 structures: T1w 0.664 / 0.668 (3T / 7T), FLAIR 0.637 / 0.636, T2w 0.629 / 0.620. T1w is the
  best and tightest (min 0.58 at 3T, 0.62 at 7T); the three contrasts are within 0.05.
- `R` and `P` behave the same on T1w. On T2w the 3T `sub-R*` cases spread down to 0.45 (median 0.631 vs 0.664 for `P`).
  FLAIR 3T `sub-P*` (thick-slice scans) is slightly below FLAIR 3T `sub-R*` (0.620 vs 0.639).
- Same 20 `P` subjects at 3T and 7T: FLAIR better at 7T in all 20 (+0.041), T1w the same (−0.000), **T2w lower at 7T in
  19 / 20** (−0.028).

## 2
- Large structures agree well: WM 0.84–0.93, GM 0.80–0.86, cerebellum GM 0.84–0.91, caudate / putamen / pallidum
  0.75–0.90, thalamus 0.68–0.80. Their volumes are within ±20 % except pallidum on T2w 3T (−22 %); GM is +8–11 % on
  T1w / T2w.
- **Brainstem:** the gray brainstem nuclei are 3.3–3.7 times NextBrain's volume (+225 to +270 %) and the white ones
  20–36 % smaller: much of NextBrain's white brainstem is labeled gray (section 6).
- **Hypothalamus** is too large (gray +33 to +84 %, white +27 to +82 %). SN/STN/RN is +25 to +57 %.
- **Small structures** stay poor: cerebellar other 0.10–0.44 (mostly labeled cerebellum WM), hippocampal WM 0.20–0.40
  (mostly labeled GM), white hypothalamus 0.36–0.46.
- Columns 17–18 take little of any NextBrain structure; CSF takes some cerebellum GM and GM (cortical surface).

## 3
- On all three contrasts the segmentation looks like NextBrain's away from the borders; the differences are the
  pial surface (CSF rim in navy), the brainstem (purple = gray nuclei over much of the pons) and the small structures.
- The ventricles are labeled as ventricles (red) and are empty in NextBrain.
- The mid-sagittal slice lies in the interhemispheric fissure, which nxb18 labels CSF; the disagreement there is the
  medial cortex and the brainstem.

## 4
- The labeled brain (16 structures, without ventricles / CSF) is **4–7 % larger than NextBrain's** (FLAIR 7T +0.5 %).
- 100 % of the extra tissue is NextBrain label 0 (Unknown, where NextBrain puts CSF): mostly GM (63–82 %), a thin rim
  along the pial surface and in the sulci; on FLAIR also WM (12 %) and brainstem (14 %).
- No tissue labels in the ventricles of the representative subject.

## 5
- nxb18 predicts ~23–27 mL of ventricles and ~140–200 mL of CSF per case (median). 81–96 % of the ventricles and
  75–92 % of the CSF lie on NextBrain background.
- **CSF on tissue** (9–13 %, 12–27 mL; FLAIR 7T 25 %, 37 mL) lies on the cortical surface (`ctx-*`) and on the
  cerebellar cortex (molecular / granular layer, 25–41 % of it in the representative subject).
- **Ventricles on tissue** (4–19 %, 1–4 mL) lie on periventricular WM and the caudate border, most on FLAIR. No
  ventricles or CSF inside the deep gray nuclei.

## 6
- **Brainstem:** 7.2–7.8 mL of NextBrain white brainstem nuclei per subject is labeled *gray* brainstem nuclei, in every
  contrast. It is mostly NextBrain `pons` (580, 70–81 %), plus hindbrain white matter and midbrain: nxb18 labels most of
  the ventral pons and part of the midbrain as gray nuclei. Only 2–3 mL gets neither brainstem label (SN/STN/RN, WM,
  cerebellum WM at the borders).
- **Thalamus:** gray and white thalamus agree with NextBrain better than the other structures of the region
  (Dice 0.68–0.80); the border between them is still shifted.

## 7
- Caudate + accumbens is close to NextBrain: median volume within ±2 % at 3T (FLAIR 7T +16 %, T2w 7T +8 %), Dice
  0.76–0.86. **No ventricle filling on T2w** (median 9.1 vs 9.3 mL at 3T).
- The nxb18 caudate outside NextBrain's caudate is small (1.4 mL T1w, 2.0 mL T2w in this subject), on the neighboring
  WM (54–67 %) and the ventricle border (NextBrain label 0).

## 8
- The worst 3T cases are again `sub-R*` subjects with **enlarged ventricles**: `sub-R0370` (T1w 0.58, T2w 0.47),
  `sub-R0393` (T1w 0.60, FLAIR 0.56), `sub-R0411` (FLAIR 0.57, T2w 0.45), `sub-R0459`, `sub-R0342`, `sub-R0345`.
- The ventricles are mostly labeled as ventricles, but parts of them still get tissue labels (caudate and thalamus in
  the frontal horn of `sub-R0370`, caudate colors in the middle of `sub-R0411`'s ventricles). The brainstem
  is labeled as brainstem. Their volume error is 31–73 % (`sub-R0342` FLAIR and `sub-R0370` T2w the highest).

## 9
- Below ~2 mL Dice spreads between 0 and 0.7. Volumes track NextBrain moderately for SN/STN/RN, the brainstem nuclei and
  the hypothalamus (Pearson r 0.35–0.9), and not for cerebellar other (r −0.3 to 0.3) or white hypothalamus (0.2–0.5).
- Cerebellar other is labeled as cerebellum WM, hippocampal WM as GM; for these structures Dice mostly reflects how
  each method defines them.

## 10
- Same patterns at 7T on `sub-P0016`: rim of extra GM (58–110 mL), CSF on NextBrain tissue 20–33 mL (FLAIR the highest),
  ventricles on tissue 1–4 mL, and 6.2–6.5 mL of NextBrain white brainstem labeled gray brainstem nuclei.
- Worst 7T T2w cases (none has a 7T T1w): `sub-R0757` (0.53, enlarged ventricles), `sub-R0821` (0.54, dark lower half of
  the image from B1 inhomogeneity: the brainstem is labeled brainstem, but the cerebellum in the dark region is too
  large and the cortex there is lost), `sub-R0755` (0.58).
