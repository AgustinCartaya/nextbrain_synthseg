Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-08 from the
executed notebook and checked against results/*.csv. Δ = e004 − e005 (e004 = nxb18-tree images, e005 =
nxbsimplified-tree images; same label maps, same 233-label space, both merged to nxb18). 7T only.

## 1
- **e004 is better in all three contrasts** (mean Dice of the 16 structures): T1w 0.618 → 0.637 (+0.019 ± 0.006,
  e004 better in 254 / 255 cases), FLAIR 0.591 → 0.605 (+0.014 ± 0.009, 94 %), T2w 0.592 → 0.604 (+0.012 ± 0.009,
  95 %); Wilcoxon p < 1e-15 in all three.
- Small but very consistent: only 12 / 460 cases are worse with e004 (FLAIR 6, T2w 5, T1w 1), the largest loss is
  −0.014 (largest gain +0.038).
- `sub-P*` and `sub-R*` gain about the same (T1w +0.019 / +0.019, FLAIR +0.012 / +0.014, T2w +0.017 / +0.011).

## 2
- **The e004 gain is in the small deep structures**, in every contrast: gray brainstem nuclei +0.048 to +0.057
  (e004 better in 97–100 % of the cases), gray hypothalamus +0.039 to +0.052 (median volume +38–46 % → +15–19 %),
  white hypothalamus +0.012 to +0.041, SN/STN/RN +0.010 to +0.045. White brainstem nuclei +0.038 / +0.052 on FLAIR / T2w.
- **T1w**: thalamus +0.026 (white) / +0.036 (gray), hippocampal WM +0.063 (volume +21 → +3 %), cerebellar other +0.043.
  Caudate (−0.010) and putamen (−0.012, e004 worse in 100 % of the cases) are slightly worse.
- **FLAIR**: pallidum +0.045, caudate +0.025 (volume +31 → +14 %), putamen +0.016. Worse: **cerebellar other −0.097**
  (0.344 → 0.247; e005 predicts more of it on FLAIR) and cerebellum WM −0.027.
- **T2w**: cerebellum WM −0.021 is the only loss above 0.01.
- Large structures (WM, GM, cerebellum GM) change by ≤ 0.015. Unchanged in both: the gray brainstem nuclei are
  ~3.2 times NextBrain's volume (+210 to +247 %) and cerebellar other is mostly absent on T1w / T2w.

## 3
- Caudate Δ is small: −0.010 on T1w (e004 better in 20 % of the cases), +0.025 on FLAIR (88 %), +0.010 on T2w (79 %).
  On FLAIR / T2w e005 has the larger caudate (median volume +31 / +18 % vs +14 / +9 %).
- Ventricles and CSF are almost the same in both: per case about 20–23 mL of NextBrain background labeled ventricles,
  100–156 mL labeled CSF, < 0.5 mL labeled caudate. NextBrain tissue labeled ventricles: 2.2–8.4 mL (slightly less
  with e004 on FLAIR, 6.3 vs 8.4); labeled CSF 19–64 mL (more with e004 on FLAIR, 64 vs 56).
- FLAIR median case `sub-R0776` (caudate 0.697 → 0.726): e005's caudate is wider at the frontal horn (10.9 vs 9.4 mL,
  extending into the WM lateral to it); both label the frontal horns ventricles.

## 4
- **Brainstem as a whole (11 + 12) is better with e004 in every case** (+0.018 to +0.020; 460 / 460). So e004 places
  the brainstem better *and* splits it better (gray +0.05, white up to +0.05; section 2).
- Representative subject `sub-P0019`. T1w: e005 cuts the gray thalamus into patches with white thalamus between them;
  e004's gray thalamus is one compact region closer to NextBrain's. Hypothalamus: tiny, both near NextBrain.
- FLAIR brainstem: both label most of the pons gray (the pons / pontine-nucleus definition mismatch of the training
  labels); e005's gray region is larger and spreads further down into the medulla, and e005 puts a thicker CSF rim
  around the brainstem.

## 5
- **Largest gain:** `sub-R0797` FLAIR, 0.558 → 0.596: the gain comes from the small structures (white / gray
  hypothalamus +0.16 / +0.10, SN/STN/RN +0.13, gray brainstem nuclei +0.08, pallidum +0.06); the whole-brain
  views are almost identical.
- **Largest loss:** `sub-R0757` T2w, 0.553 → 0.539 (very enlarged ventricles): e004 labels part of the left frontal
  horn caudate (caudate −0.17) and loses cerebellum GM (−0.11).
- **Worst cases of e005** (`sub-R0911` / `sub-R1001` T1w, `sub-R0804` / `sub-R0791` FLAIR, `sub-R0821` / `sub-R0807`
  T2w): all are also low with e004 (+0.003 to +0.020); enlarged ventricles and, in `sub-R0821` T2w, a dark lower half.
  The two models fail in the same places.
