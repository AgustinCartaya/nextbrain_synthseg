Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-11-29.

## 1
- **e003 hemis is better in every condition** (mean Dice +0.019 to +0.081, p < 1e-17) and in **every case except 18
  FLAIR 3T cases** (100 % of the cases better in the other five conditions, 89 % on FLAIR 3T).
- The gain is largest on **T2w** (+0.081 at 3T, +0.068 at 7T), then T1w 3T (+0.036), T1w 7T / FLAIR 7T (+0.023),
  FLAIR 3T (+0.019).
- **The 18 losses are all FLAIR 3T `sub-P*` subjects**: on FLAIR 3T `P` the mean Δ is −0.009 (`R` +0.022). On T2w the
  `R` subjects gain more than the `P` (+0.086 / +0.047 at 3T), so the `R` / `P` gap shrinks (0.539 / 0.617 →
  0.625 / 0.663).

## 2
- **Caudate + accumbens is the big gain**: +0.13 to +0.23 on T1w / FLAIR and +0.36 / +0.38 on T2w (0.41 → 0.78,
  0.43 → 0.81); median volume error +38–60 % (T1w / FLAIR) and +110 % (T2w) → about 0 % (+16 % on FLAIR 7T).
- **On T2w almost every structure improves**: WM +0.13 / +0.04 (3T / 7T), GM +0.13 / +0.11, cerebellum +0.04 to +0.06, gray thalamus
  +0.15 / +0.16, gray hypothalamus +0.18 / +0.19; the over-segmentation of GM (+29–43 % → +8 %) disappears.
- Also better: gray thalamus (+0.05 to +0.08 on T1w / FLAIR), gray hypothalamus on T1w (+0.08 / +0.11; volume +72–94 %
  → +37–39 %), white hypothalamus, GM on T1w (+0.04 at 3T; volume +22 → +11 %).
- **Worse with e003: white brainstem nuclei in every condition** (−0.015 to −0.044; volume −3 to −26 % → −20 to −36 %),
  with the gray brainstem nuclei getting even larger (+180–238 % → +225–270 %): more of the brainstem is called gray.
  Smaller losses: SN/STN/RN on FLAIR 3T (−0.026), pallidum on T2w 3T (−0.018), hippocampal WM on FLAIR / T2w 3T
  (−0.014), cerebellum WM on T1w 7T (−0.011).
- On FLAIR 3T `P` subjects (the 18 losses): gray hypothalamus −0.11, white brainstem nuclei −0.04, SN/STN/RN −0.04, WM
  −0.02 and caudate −0.03 (these subjects had no caudate problem with e001: 0.825).

## 3
- **The ventricles are now a label and the caudate problem of e001 hemis is gone.** In the median case (`sub-R0381` T1w
  3T, caudate Dice 0.675 → 0.891) e001 fills both frontal horns with caudate; e003 labels them ventricles (17) and the
  caudate follows the NextBrain outline.
- NextBrain background labeled caudate: median 3.6–5.9 mL per case (T1w / FLAIR) and 11–13 mL (T2w) with e001 → 0.2–0.5
  mL with e003. e003 labels about 19–25 mL of NextBrain background as ventricles and 106–172 mL as CSF (counted as
  background in this 16-structure evaluation, so they do not lower the Dice).
- Caudate Dice better in 99–100 % of the cases on T1w and T2w, 83–88 % on FLAIR.

## 4
- **Brainstem as a whole (11 + 12) is a bit better with e003** in every condition (+0.009 to +0.025; e003 better in
  94–99 % of the cases). The loss of section 2 is the gray / white split inside the brainstem, not its outline: in
  `sub-P0006` FLAIR 7T e003 labels a larger part of the pons / medulla as gray brainstem nuclei.
- **Thalamus / hypothalamus** (`sub-P0006` T1w 3T): similar thalamus in both; e001 spreads gray-hypothalamus and GM
  labels into the dark CSF spaces around the third ventricle and the hypothalamus; e003 labels these spaces ventricles
  / CSF, leaving a hypothalamus closer to NextBrain's (the T1w gray-hypothalamus gain of section 2).
- e003 also labels the third ventricle and the temporal horns as ventricles, and the sulci / cisterns as CSF.

## 5
- **Largest gain:** `sub-R0411` T2w 3T, 0.255 → 0.445 (also the worst T2w case of e001). Very enlarged ventricles:
  e001 fills them with GM / WM / thalamus / caudate labels; e003 labels them ventricles and finds the caudate,
  putamen, thalamus at their place.
- **Largest loss:** `sub-P0005` FLAIR 3T, 0.654 → 0.631 (small). A thick-slice FLAIR; both look similar at the
  whole-brain level; the differences are in the small midline / brainstem structures (section 2).
- **The worst T2w cases of e001 all improve by +0.10 to +0.19:** 3T `sub-R0411` 0.255 → 0.445, `sub-R0370`
  0.319 → 0.474, `sub-R0345` 0.384 → 0.510; 7T `sub-R0821` 0.418 → 0.537, `sub-R0757` 0.436 → 0.531, `sub-R0755`
  0.477 → 0.575. All have enlarged ventricles, which e003 labels as ventricles instead of tissue.
