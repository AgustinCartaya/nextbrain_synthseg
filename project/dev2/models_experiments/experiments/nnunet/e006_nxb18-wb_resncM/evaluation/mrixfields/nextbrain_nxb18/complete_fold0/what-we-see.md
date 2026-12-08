Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-08
from the executed notebook and checked against results/*.csv and confusion_7T.npz. "nxb18" = e006's prediction
(complete_fold0). NextBrain is an automatic reference: lower Dice means "disagrees with NextBrain".

## 1
- Mean Dice of the 16 structures at 7T: T1w 0.663 ± 0.013, FLAIR 0.631 ± 0.022, T2w 0.632 ± 0.018 (min 0.616 / 0.570 /
  0.561). T1w is the best and tightest.
- `sub-P*` (20 per contrast) are above `sub-R*` on FLAIR (median 0.655 vs 0.629) and T2w (0.642 vs 0.632); on T1w they
  agree (0.664 vs 0.663).

## 2
- Large structures agree well: WM 0.84–0.93, GM 0.79–0.86, cerebellum GM 0.85–0.87, caudate + accumbens 0.75–0.87,
  putamen 0.81–0.86, pallidum 0.80–0.89, thalamus white 0.71–0.79 / gray 0.67–0.78.
- **Brainstem:** gray brainstem nuclei Dice 0.27–0.29 with 3–3.4 times NextBrain's volume (median +198 to +238 %);
  40–44 % of NextBrain's white brainstem nuclei are labeled gray (confusion row 12).
- **Hypothalamus** too large (gray +22 to +59 %, white +11 to +56 %); 19–37 % of NextBrain's white hypothalamus is
  labeled gray. SN/STN/RN +24 to +49 %.
- **Cerebellar other** is mostly labeled cerebellum WM (71–89 %): Dice 0.21 (T1w), 0.33 (FLAIR), 0.09 (T2w), volume
  −59 to −70 %. Hippocampal WM 0.29–0.36, half of it (50–55 %) labeled GM.
- Columns 17–18: CSF takes 5–10 % of NextBrain's cerebellum GM and 2–10 % of GM (10 % on FLAIR); ventricles take
  4–7 % of hippocampal WM and 3–7 % of caudate.

## 3
- Representative subject `sub-P0018` (7T Dice T1w 0.662, FLAIR 0.639, T2w 0.643; medians 0.663 / 0.634 / 0.636).
- The disagreement is a thin rim along the cortex and the inside of the brainstem (gray vs white nuclei); the deep
  nuclei boundaries match well.

## 4
- Labeled tissue (sum of the 16 structures): nxb18 is +5.4 % (T1w) and +6.3 % (T2w) above NextBrain, −2.3 % on FLAIR.
- The tissue only nxb18 labels (104 / 59 / 101 mL on the shown T1w / FLAIR / T2w cases) lies entirely on NextBrain
  background and is mostly GM (74–85 %): a slightly wider cortical ribbon on the outer surface and in the sulci.

## 5
- Ventricles: median 22–24 mL; 6 % (T1w), 14 % (T2w) and 19 % (FLAIR) of them lie on NextBrain tissue, mostly forebrain
  WM next to the ventricle walls.
- CSF: median 158–192 mL; 9 % (T2w), 11 % (T1w) and 32 % (FLAIR) lies on NextBrain tissue, mostly cortex (and on
  FLAIR / T2w the cerebellar cortex layers): on FLAIR the dark sulci are partly labeled CSF.

## 6
- In the brainstem nxb18 labels much of NextBrain's white nuclei as gray: 7.9–8.6 mL per shown case, two thirds of it
  NextBrain's *pons* (66–79 %), the rest hindbrain WM and midbrain. The figures show a large gray (purple) block in the
  pons where NextBrain has white with scattered gray.
- Thalamus: 18–24 % of NextBrain's gray thalamus is labeled white thalamus.

## 7
- Caudate + accumbens: T1w median volume −4 % (Dice 0.87), FLAIR +15 % (0.75), T2w +7 % (0.81).
- The extra caudate on T2w is mostly forebrain WM next to the ventricle (77–87 % on the shown cases), i.e. the caudate
  border is pushed into the periventricular WM.

## 8
- The three worst cases of each contrast are all `sub-R*`: T1w 0.616–0.624, FLAIR 0.570–0.577, T2w 0.561–0.591.
- `sub-R0821_ses-7T_T2w` (0.561): strong intensity drop in the lower brain (7T field inhomogeneity); the two
  segmentations disagree most there (cerebellum, and a brainstem labeled mostly gray nuclei by nxb18).

## 9
- Volume correlation with NextBrain across subjects is high for the large structures (r 0.77–0.99) and low for the small
  ones: white hypothalamus r 0.35–0.53, cerebellar other −0.05 (T1w) to 0.42 (T2w), hippocampal WM 0.34 (T2w) to 0.80
  (T1w).
- Dice drops with size: the structures below ~3 mL (hypothalamus, cerebellar other, hippocampal WM, gray brainstem
  nuclei) are mostly below 0.7 and several below 0.4.
