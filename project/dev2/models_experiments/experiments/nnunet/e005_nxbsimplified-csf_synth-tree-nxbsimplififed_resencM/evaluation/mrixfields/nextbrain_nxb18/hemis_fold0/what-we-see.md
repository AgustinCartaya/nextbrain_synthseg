Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-05
from the executed notebook and checked against results/*.csv and confusion_7T.npz. "nxb18" = e005's prediction merged
to nxb18. Comparisons with e004 / e003 are for context only (their own leaves, same cases and reference).

## 1
- Mean Dice of the 16 structures at 7T: T1w 0.618 ± 0.011, FLAIR 0.591 ± 0.021, T2w 0.592 ± 0.016 (min 0.579 / 0.540 /
  0.524). T1w is the best and tightest.
- `sub-P*` and `sub-R*` agree on T1w (median 0.615 / 0.619); on FLAIR and T2w the `P` subjects are a bit higher
  (0.608 vs 0.588, 0.598 vs 0.592).
- For context: e004 (same labels, images from the nxb18 tree) 0.637 / 0.605 / 0.604, so e005 is 0.012–0.019 lower;
  per case e005 is lower in 99.6 % (T1w), 94 % (FLAIR) and 95 % (T2w) of the cases.

## 2
- Large structures agree well: WM 0.83–0.92, GM 0.78–0.85, cerebellum GM 0.79–0.82, caudate / putamen / pallidum
  0.72–0.86, thalamus 0.64–0.70.
- **Brainstem:** gray brainstem nuclei 3.1–3.4 times NextBrain's volume (median +213 to +247 %), white ones 20–27 %
  smaller: 35 % (T1w) to 44–45 % (FLAIR, T2w) of NextBrain's white nuclei are labeled gray (confusion row 12).
- **Hypothalamus** too large (gray +38 to +46 %, white +90 to +120 %); SN/STN/RN +19 to +46 %.
- **Cerebellar other** almost absent on T1w / T2w (Dice 0.08 / 0.07, volume −84 / −77 %; 95 / 92 % labeled cerebellum
  WM). FLAIR is better (0.34, −51 %, 69 % to cerebellum WM). Hippocampal WM 0.26–0.29, 53–54 % of it labeled GM.
- Columns 17–18: CSF takes 11–16 % of NextBrain's cerebellum GM and 2–3 % (T1w, T2w) to 9 % (FLAIR) of GM. Ventricles
  take 5–8 % of hippocampal WM, 4–6 % of gray hypothalamus and 3–9 % of caudate.
- Vs e004, the largest drops are gray brainstem nuclei (−0.05 to −0.06), gray hypothalamus (−0.04 to −0.05), white
  brainstem (FLAIR / T2w −0.04 / −0.05), hippocampal WM (T1w −0.06) and the thalamus (T1w −0.03 / −0.04). Cerebellum WM
  is better (+0.02 / +0.03 on FLAIR / T2w) and cerebellar other on FLAIR (+0.10).

## 3
- Representative subject `sub-P0019` (7T Dice T1w 0.616, FLAIR 0.593, T2w 0.588; medians 0.619 / 0.591 / 0.593).
- Same subject as in the e004 / e003 leaves, so the figures can be compared side by side.

## 4
- Sum of the 16 structures vs NextBrain: T1w +6.1 %, T2w +4.6 %, FLAIR −1.4 % (mean over cases).
- In the representative subject the tissue only in nxb18 lies entirely on NextBrain background (T1w 142 mL, FLAIR 61 mL,
  T2w 96 mL). It is mostly GM (72–88 %): a thicker cortex on the pial side.

## 5
- Medians per case: ventricles 24.9–28.9 mL, CSF 162–169 mL.
- Ventricles on NextBrain tissue: 9 % (T1w), 21 % (T2w), 28 % (FLAIR). CSF on NextBrain tissue: 12–13 % (T1w, T2w),
  32 % (FLAIR).
- Representative subject: ventricles on tissue (4.7 / 16.5 / 10.9 mL on T1w / FLAIR / T2w) are 84–86 % forebrain white
  matter. CSF on tissue (16–48 mL) is 36–54 % cerebellar cortex (granular / molecular layers), the rest cerebral cortex.

## 6
- Representative subject: 7.2 (T1w), 8.9 (FLAIR), 8.6 mL (T2w) of NextBrain white brainstem is labeled gray nuclei. It is
  mostly `pons` (52–72 %), then white matter of brainstem (611, 19–30 %) and midbrain (8–13 %).
- Another 2.3–3.0 mL of NextBrain 12 goes to neither 11 nor 12 (WM, cerebellum, SN/STN/RN, CSF).
- Thalamus: white / gray thalamus are confused at their border (18–24 % each way in the confusion matrices).

## 7
- Caudate + accumbens median volume difference: T1w +3 %, FLAIR +31 %, T2w +18 % (Dice 0.86 / 0.73 / 0.79). FLAIR and
  T2w are more over-segmented than in e004 (+14 / +9 %).
- Representative subject: the extra caudate is forebrain WM (44 % T1w, 76 % T2w) and NextBrain background (45 % T1w,
  14 % T2w), i.e. at the ventricle / WM border.
- T2w case at the 90th percentile (`sub-R0817`, +35 %): same pattern (WM 76 %, background 8 %).

## 8
- Worst cases: T1w `sub-R0911` 0.579, `sub-R1001` 0.581, `sub-R0942` 0.585; FLAIR `sub-R0804` 0.540,
  `sub-R0791` 0.544, `sub-R0784` 0.549; T2w `sub-R0821` 0.524, `sub-R0807` 0.553, `sub-R0757` 0.553.
- `sub-R0911` T1w, `sub-R0804` FLAIR and `sub-R0821` / `sub-R0757` T2w are also among e004's worst cases (enlarged
  ventricles; `sub-R0821` T2w has a dark lower half).

## 9
- Volumes track NextBrain across subjects for the large structures (r ≥ 0.74 for labels 1–7; gray thalamus 0.61–0.86). They track much less for white hypothalamus (r 0.26–0.59), cerebellar other (0.06–0.19),
  SN/STN/RN on FLAIR (0.34) and gray brainstem nuclei on FLAIR / T2w (0.51 / 0.45).
- Zooms: the white hypothalamus is about twice NextBrain's size; cerebellar other is almost all labeled cerebellum WM
  on T1w / T2w; about half of hippocampal WM is labeled GM (section 2).
