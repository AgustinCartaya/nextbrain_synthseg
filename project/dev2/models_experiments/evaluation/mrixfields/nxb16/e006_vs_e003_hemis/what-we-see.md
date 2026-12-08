Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-08 from the
executed notebook and checked against results/*.csv and the confusion_7T.npz of both evaluations. Δ = e006 − e003.
NextBrain is an automatic reference: lower Dice means "disagrees with NextBrain".

## 1
- Mean Dice of the 16 structures, e003 → e006: T1w 0.668 → 0.663 (−0.005, e006 better in 18 % of cases), FLAIR
  0.636 → 0.631 (−0.005, 31 %), **T2w 0.620 → 0.632 (+0.012, 98 %)**. All three are significant (Wilcoxon p < 1e-6)
  but small, the size of a run-to-run difference.
- One structure explains the T1w / FLAIR losses: without cerebellar other (15) the means are T1w −0.0005 (46 % of
  cases better), FLAIR +0.003 (60 %), T2w +0.014 (100 %).
- `sub-P*` and `sub-R*` behave alike (Δ P / R: T1w −0.003 / −0.005, FLAIR −0.007 / −0.005, T2w +0.008 / +0.013).

## 2
- **Gains (e006):** gray hypothalamus +0.071 (FLAIR, 96 % of cases) and **+0.122 (T2w, 100 %)**, white hypothalamus
  +0.056 on T2w; gray brainstem nuclei +0.019 / +0.028 (T2w / FLAIR); caudate +0.016 on T1w (98 %); white brainstem
  nuclei +0.017 on T1w. The hypothalamus is less oversized: gray +37 / +84 / +66 % → +22 / +59 / +23 % (T1w / FLAIR /
  T2w), white +82 / +40 / +53 % → +56 / +11 / +36 %.
- **Losses (e006):** cerebellar other −0.077 (T1w, 3 % better) and −0.119 (FLAIR): e006 labels even more of it
  cerebellum WM (T1w 76 → 85 %, FLAIR 59 → 71 % of NextBrain's cerebellar other), volume −28 / −34 % → −59 / −63 %.
  Also cerebellum WM on FLAIR / T2w (−0.016 / −0.019, volume −16 / −13 % → −24 / −23 %), hippocampal WM −0.029 on T1w
  (volume +22 % → −3 %), thalamus (−0.006 to −0.015; gray thalamus volume −4 / +1 / −8 % → −10 / −7 / −15 %), pallidum
  (−0.008 to −0.019), SN/STN/RN −0.023 on FLAIR.
- Large structures (WM, GM, cerebellum GM, putamen) change by less than 0.012. The common errors stay: gray brainstem
  nuclei 2–2.6 times NextBrain's volume in both, cerebellar other mostly cerebellum WM, hippocampal WM half GM.

## 3
- **No stray labels from predicting the whole image:** NextBrain background labeled as one of the 16 structures more
  than 5 mm from NextBrain's brain is 0.3–0.6 mL per case (median) for both; > 1 mL in 41 / 255 T1w cases for e006
  (13 for e003), 2 / 104 FLAIR and 2 / 101 T2w (8 and 3). The case with the most (`sub-P0009` T1w, 3.6 mL) is
  cortex / cerebellum GM just outside NextBrain's outline, not tissue in the skull or neck.
- Near the brain (≤ 5 mm) e006 labels less NextBrain background than e003 (78 / 37 / 84 vs 82 / 54 / 88 mL, T1w / FLAIR
  / T2w).
- CSF: e006 labels more (bg as CSF 170 / 118 / 143 vs 149 / 106 / 132 mL) and more of NextBrain's tissue as CSF
  (21 / 56 / 13 vs 19 / 37 / 12 mL; FLAIR +18 mL, the dark sulci). Ventricles: the same (≈ 19–23 mL on background,
  1–4 mL on tissue).
- Caudate: +0.016 on T1w (0.850 → 0.866, volume −1 → −4 %), unchanged on FLAIR / T2w (still +15 / +7 % too large).

## 4
- **The brainstem is placed better by e006** (union 11 + 12): T1w 0.836 → 0.852 (251 / 255), FLAIR 0.789 → 0.818
  (104 / 104), T2w 0.831 → 0.849 (93 / 101). The gray / white split inside does not improve: the pons is a gray block in
  both.
- **Midline (representative subject `sub-P0018`):** e003's hemisphere cut leaves a seam at the midsagittal plane (a
  thin line through the brainstem and labels like ventricle / GM / white brainstem in the midline gaps); e006 labels
  the interhemispheric fissure, third ventricle and the space between the thalami as CSF, so the hypothalamus and
  thalamus walls next to the midline are cleaner. That fits the hypothalamus gains.
- Side effect: e006 labels some midline tissue CSF. 6–8 % of NextBrain's gray brainstem nuclei and 2–4 % of gray thalamus
  / hypothalamus become CSF with e006 (e003: ≤ 1 %; e003 puts 2–3 % of the hypothalamus in the ventricles instead).

## 5
- Largest gain `sub-R0780` T2w 0.586 → 0.623; largest loss `sub-R0793` FLAIR 0.668 → 0.640. In the largest gain e003
  labels the midline and the third ventricle region irregularly while e006 is clean. In the largest loss the two look
  alike in the whole-brain views, apart from more CSF in e006's sulci.
- The worst cases are the same for both (T1w `sub-R0911`, `sub-R0826`; FLAIR `sub-R0757`, `sub-R0804`; T2w
  `sub-R0757`, `sub-R0821`). On the two worst T2w cases e006 is +0.024 / +0.037 better.
