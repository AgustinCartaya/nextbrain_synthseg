Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-03
from the executed notebook and checked against results/*.csv. "nxb18" = e004's prediction merged to nxb18.

## 1
- Mean Dice of the 16 structures at 7T: T1w 0.637 ± 0.013, FLAIR 0.605 ± 0.019, T2w 0.604 ± 0.020. T1w is the best
  and tightest (min 0.584); the three contrasts are within 0.035.
- `sub-P*` and `sub-R*` agree on T1w (median 0.633 / 0.638); on FLAIR and T2w the `P` subjects are higher
  (0.621 vs 0.601, 0.618 vs 0.603) and the `R` cases spread lower (T2w down to 0.528).

## 2
- Large structures agree well: WM 0.83–0.93, GM 0.78–0.85, cerebellum GM 0.80–0.82, caudate / putamen / pallidum
  0.75–0.87, thalamus 0.64–0.73.
- **Brainstem:** the gray brainstem nuclei are about 3.1–3.4 times NextBrain's volume (median +210 to +237 %) and the
  white ones 19–28 % smaller: 38–41 % of NextBrain's white nuclei are labeled gray (confusion row 12).
- **Hypothalamus** too large (gray +15 to +19 %, white +96 to +108 %); SN/STN/RN +14 to +33 %.
- **Cerebellar other** is almost absent (Dice 0.08–0.25, volume −68 to −84 %): 78–92 % of it is labeled cerebellum WM,
  which is +23 % on T1w. Hippocampal WM 0.27–0.35, about half of it labeled GM.
- Columns 17–18: CSF takes 10–14 % of NextBrain's cerebellum GM and 3 % (T1w, T2w) to 11 % (FLAIR) of GM (cortical
  surface). Ventricles take 6–10 % of hippocampal WM, 3–6 % of gray hypothalamus and 5–7 % of caudate on FLAIR / T2w.

## 3
- Representative subject `sub-P0019` (7T Dice T1w 0.642, FLAIR 0.610, T2w 0.610; medians 0.637 / 0.604 / 0.606).
- Away from the borders the segmentation looks like NextBrain's. The differences are the pial surface (navy CSF rim),
  the brainstem (purple gray nuclei over much of the pons), and the small structures.
- The ventricles are labeled (red) where NextBrain is empty. On T1w a ventricle blob also covers WM in front of the
  right frontal horn.
- The mid-sagittal slice lies in the interhemispheric fissure (CSF / medial cortex), so the disagreement there is large.

## 4
- Sum of the 16 structures vs NextBrain: T1w +5.0 %, T2w +5.1 %, FLAIR −1.9 % (mean over cases).
- In the representative subject the tissue only in nxb18 lies entirely on NextBrain background (T1w 135 mL, FLAIR 61 mL,
  T2w 91 mL). It is mostly GM (71–88 %): a thicker cortex on the pial side.
- Blue (tissue only in NextBrain) is mainly periventricular WM labeled ventricle (T1w frontal horn).

## 5
- Medians per case: ventricles 24.9–26.7 mL, CSF 157–179 mL.
- Ventricles on NextBrain tissue: 9 % (T1w), 21–25 % (T2w, FLAIR). CSF on NextBrain tissue: 12–13 % (T1w, T2w),
  37 % (FLAIR).
- Representative subject: ventricles on tissue (6.6 / 12.8 / 11.2 mL on T1w / FLAIR / T2w) are 82–85 % forebrain
  white matter around the ventricles. CSF on tissue (17–55 mL) is cerebellar cortex (granular / molecular layers,
  24–42 %) and cerebral cortex.

## 6
- Representative subject: 6.7 (T1w), 8.3 (FLAIR), 8.2 mL (T2w) of NextBrain white brainstem is labeled gray nuclei. It is
  mostly `pons` (61–79 %), then hindbrain WM and midbrain. On the images, purple covers the central pons and medulla.
- Another 2.7–3.2 mL of NextBrain 12 goes to neither 11 nor 12 (WM, cerebellum, SN/STN/RN, CSF at the surface).
- Thalamus: white / gray thalamus are confused at their border (14–26 % each way in the confusion matrices).

## 7
- Caudate + accumbens median volume: T1w −2 %, FLAIR +14 %, T2w +9 % (Dice 0.86 / 0.76 / 0.81).
- Representative subject: the extra caudate is forebrain WM (37 % T1w, 63 % T2w) and NextBrain background (57 % T1w,
  25 % T2w), at the ventricle border, i.e. not ventricles filled with caudate.
- T2w case at the 90th percentile (`sub-R0786`, +18 %): same pattern (WM 57 %, background 25 %).

## 8
- Worst cases: T1w `sub-R0911` 0.584, `sub-R0826` 0.588, `sub-R0986` 0.588; FLAIR `sub-R0757` 0.556,
  `sub-R0804` 0.559, `sub-R0821` 0.562; T2w `sub-R0821` 0.528, `sub-R0757` 0.539, `sub-R0755` 0.555.
- Most worst cases have enlarged ventricles (e.g. `sub-R0911` T1w, `sub-R0757` FLAIR). The ventricle label (red) spreads
  over the periventricular WM and caudate border, and the CSF rim and pial GM differ more than usual.
- `sub-R0821` T2w also has a dark lower half (B1 inhomogeneity). There the cerebellum and inferior brain are labeled CSF
  (navy) or a large gray brainstem.

## 9
- Dice rises with structure size. Between ~0.1 and 3 mL the structures sit between 0 and ~0.6 (cerebellar other
  near 0–0.3, white hypothalamus ~0.3–0.4). Above 10 mL they are ≥ 0.5.
- Volumes track NextBrain across subjects for the large structures (r ≥ 0.78 for labels 1–7). They track much less for
  white hypothalamus (r 0.35–0.53) and cerebellar other (r −0.03 to 0.46), and for gray brainstem nuclei on T2w (0.33).
- Zooms: the white hypothalamus is about twice NextBrain's size. Cerebellar other (NextBrain's scattered voxels inside
  the cerebellar WM) is almost all labeled cerebellum WM. About half of hippocampal WM is labeled GM (section 2).
