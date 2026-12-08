Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-08 from the
executed notebook and checked against results/*.csv and both confusion_7T.npz. Δ = e004 − e005 (e004 = nxb18-tree
images, e005 = nxbsimplified-tree images; same label maps, same 233-label space). 230 structures, 7T only.

## 1
- **e004 is better in all three contrasts**, clearly on T1w only: T1w 0.236 → 0.252 (+0.016 ± 0.007, e004 better in
  98 % of the cases, p 3e-43), FLAIR 0.207 → 0.210 (+0.004 ± 0.007, 71 %, p 8e-8), T2w 0.210 → 0.216 (+0.006 ± 0.007,
  83 %, p 4e-12). `P` / `R` gain about the same.
- After merging to nxb18 (16 structures) the Δ were +0.019 / +0.014 / +0.012. On T1w the fine-label gain is about as
  large as the merged one; on FLAIR / T2w most of the merged gain does not show on the fine labels. Per case the two
  Δ are only moderately correlated (r 0.38–0.49): 51 cases are worse with e004 on the fine labels (FLAIR 30, T2w 16,
  T1w 5), against 12 after merging.

## 2
- The T1w gain is the same in every size group (+0.015 / +0.017 / +0.016 for < 0.064 / 0.064–0.64 / > 0.64 mL;
  95–96 % of the cases). On FLAIR / T2w the gains are +0.003 to +0.008 per group, largest for the > 0.64 mL structures.
- **Structure by structure the two models differ a lot, in both directions:** with BH q < 0.05, 128 structures are
  better and 67 worse with e004 on T1w, 89 / 83 on FLAIR, 87 / 69 on T2w (of 230). The mean Δ is the small balance of
  many ±0.05–0.25 changes.

## 3
- **Better with e004 in all three contrasts (regions):** white hypothalamus (+0.028 to +0.049), white brainstem
  nuclei (+0.026 to +0.047), gray brainstem nuclei (+0.023 to +0.029), WM region (+0.021 to +0.025: anterior
  commissure, fornix, optic structures...), gray hypothalamus (+0.012 to +0.023), pallidum, cerebellum GM.
- **Worse with e004:** cerebellum WM (−0.004 to −0.027), caudate + accumbens on T1w / T2w (−0.013 / −0.015), putamen
  on T1w (−0.023, claustrum), hippocampal WM on FLAIR / T2w (−0.018 / −0.019, the strata lacunosum-moleculare).
- Cerebellar other changes sign with contrast (T1w +0.083, FLAIR −0.034), as in the merged comparison.
- Thalamus (66 nuclei) and the gray-matter region (66: cortex, amygdala, hippocampal subfields) change by ≤ 0.016:
  e004 better on T1w, ≈ 0 or slightly worse on FLAIR / T2w.

## 4
- **Largest gains (> 0.064 mL):** periaqueductal gray +0.20 to +0.26 in every contrast (0.30–0.33 → 0.50–0.59),
  midbrain +0.11 to +0.13, superior cerebellar peduncle +0.08 to +0.10, alveus +0.03 to +0.11, anterior commissure,
  uncal subiculum, posterior lateral hypothalamic area, lateral dorsal thalamic nucleus, rostral VL.
- **Largest losses:** strata lacunosum-moleculare of uncal / caudal CA1 (−0.05 to −0.13), small medial thalamic nuclei
  (parafascicular, centromedian medial division, periventricular area, anteroventral: −0.02 to −0.07), claustrum
  (−0.08 on T1w), amygdaloid complex, lateroventral STh, red nucleus on T2w (−0.14), dentate nucleus on FLAIR (−0.11).
- Same direction with q < 0.05 in all three contrasts: 54 structures better, 33 worse. The better ones are mostly
  brainstem (9 of 22, none worse), hypothalamus (12 / 3) and WM (4 / 1); thalamus (10 / 12) and gray matter (14 / 10)
  are split.

## 5
- **Where the errors go is almost unchanged.** Mean over structures (T1w / FLAIR / T2w): same label 29.7 → 30.8,
  25.4 → 25.3, 25.5 → 25.4 %; another structure of the same nxb18 region 27–30 % in both; another region 34–41 % in
  both. Volume-weighted: 84.3 → 84.5, 75.2 → 75.2, 77.7 → 77.8 % same label.
- T1w by region: e004 gains on same label in the gray brainstem nuclei (+6.5 points, 12 fewer to another region),
  cerebellar other (+6.5), white hypothalamus (+6.1) and WM (+2.4); it loses in caudate (−4.7), putamen (−3.4) and
  cerebellum WM (−2.8), where more goes to another region.
- **The definition mismatches are the same in both:** NextBrain `pons` → `pontine_nucleus` 64–71 % (pons itself
  2–6 %), SN compact → reticular 41–55 %; they come from the shared training label maps, not from the images.

## 6
- Representative subject `sub-P0016` (e004 T1w 0.258, FLAIR 0.219, T2w 0.216; e005 0.242 / 0.217 / 0.218).
- Whole slices: the two models give almost the same parcellation; e004 ≠ e005 lights up the internal borders of the
  deep structures and the cortex / CSF boundary, not whole structures.
- Thalamus: same fine nucleus 39 → 44 %, in the thalamus 88 → 87 %. e004 is better on the large nuclei (lateral
  posterior 0.56 → 0.68, medial pulvinar 0.57 → 0.64, parvocellular MD 0.47 → 0.54, VA 0.59 → 0.65).
- Brainstem: same label 26 → 30 %, in the brainstem 91 → 92 %. Midbrain 0.35 → 0.52 and periaqueductal gray
  0.36 → 0.62 (the main gains of section 4); `pons` ≈ 0 in both (basis pontis labeled `pontine_nucleus`).
- Left hippocampus: same label 38 → 41 %, in the hippocampus 87 % in both; alveus 0.30 → 0.40, uncal subiculum
  0.13 → 0.31, uncal CA1 lacunosum-moleculare 0.35 → 0.21.

## 7
- **Largest gain:** `sub-R0925` T1w, 0.241 → 0.274: periaqueductal gray +0.31, reticular and rostral VL thalamic
  nuclei +0.25 / +0.26, midbrain +0.18; some small nuclei lose (anteroventral −0.10, dorsal raphe −0.09).
- **Largest loss:** `sub-R0757` FLAIR, 0.187 → 0.167 (very enlarged ventricles, also among the worst cases of both):
  SN compact −0.30, anterior pulvinar −0.30, posterior and centromedian thalamic nuclei −0.22 to −0.25.
- Cases worse with e004: FLAIR 30 / 104, T2w 16 / 101, T1w 5 / 255.
