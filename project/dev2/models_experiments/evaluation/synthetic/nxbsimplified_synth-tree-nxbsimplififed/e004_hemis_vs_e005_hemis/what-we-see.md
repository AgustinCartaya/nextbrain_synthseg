Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-10 from the
executed notebook and checked against results/*.csv and both confusion.npz.
e004 = trained on images from the nxb18 intensity tree; e005 = trained on images from the nxbsimplified intensity tree
(= the generator of these test images). Same label maps, same 233-label space. Synthetic case-0 images (template 0,
held out by fold 0 in both): all_gaussians 31 images (> 200 intensity classes), 20l_gaussians 35 (< 20); 232
structures vs the synthetic GT. **Δ = Dice(e004) − Dice(e005): Δ < 0 means e005 has the higher Dice, Δ > 0 means
e004 has it.** Every comparison below names the model with the higher Dice.

## 1
- **e005 has the higher mean Dice on every one of the 66 images** (Dice e005 vs e004, Δ): all_gaussians 0.338 vs
  0.297 (−0.041, e005 higher on 31 / 31 images, Wilcoxon p 9e-10), 20l_gaussians 0.313 vs 0.276 (−0.037, 35 / 35,
  p 6e-11). Per image, e005's advantage ranges from 0.011 to 0.074 (all_gaussians) and 0.008 to 0.058 (20l_gaussians).
- Per structure: all_gaussians e005 higher on 172 structures (135 with p < 0.05 over images), e004 higher on 54 (27);
  20l_gaussians e005 higher on 175 (122), e004 higher on 51 (26).
- e005 has the higher Dice for every generator contrast (Δ −0.034 to −0.047).
- e005's advantage is about the same on low-resolution / few-class images (20l_gaussians) as on high-resolution
  many-class images (all_gaussians).

## 2
- e005 has the higher Dice in every size group of both sets (Dice e005 vs e004): all_gaussians < 0.064 mL 0.213 vs
  0.179, 0.064–0.64 mL 0.491 vs 0.438, > 0.64 mL 0.728 vs 0.681; 20l_gaussians 0.187 vs 0.160, 0.457 vs 0.403, 0.694
  vs 0.649. e004 has the higher group mean on 1 image only (20l_gaussians, < 0.064 mL).
- The difference is largest for the 0.064–0.64 mL structures (Δ −0.054 in both sets).

## 3
- e005 has the higher Dice in 16 of the 18 nxb18 regions on all_gaussians. Largest: white brainstem nuclei −0.164
  (e005 higher on 7 of 8 structures), hippocampal WM −0.073, SN + STN + red nucleus −0.070, white thalamus −0.060,
  caudate + accumbens −0.049, gray brainstem nuclei −0.045, ventricles −0.040.
- e004 has the higher Dice on CSF (+0.016 all_gaussians, +0.021 20l_gaussians) and on the deep cerebellar nuclei
  (cerebellar other, +0.027 on all_gaussians, p 0.14; on 20l_gaussians e005 is higher, −0.027).
- Gray thalamus and cerebellum gray matter: nearly equal (Δ −0.016 / −0.002 on all_gaussians; −0.003 / −0.008,
  p > 0.05, on 20l_gaussians).

## 4
- e005 higher, largest differences (all_gaussians, Dice e005 vs e004): superior cerebellar peduncle 0.778 vs 0.462,
  inferior cerebellar peduncle 0.665 vs 0.385, inferior olive 0.566 vs 0.300, brainstem WM 0.700 vs 0.460, pons
  0.630 vs 0.416, red nucleus 0.644 vs 0.482, CA1 pyramidale 0.568 vs 0.428, zona incerta 0.541 vs 0.406. The same
  structures are at the top on 20l_gaussians.
- e004 higher, largest differences: optic nerve 0.737 vs 0.648, SN compact 0.460 vs 0.405, amygdaloid complex 0.462
  vs 0.411, anterior / medial pulvinar (+0.05 / +0.02), posterior thalamic nucleus (+0.05). All small (≤ 0.09).
- Structures with p < 0.05 over images and e005 higher are spread over gray matter (37), white thalamus (25), gray
  hypothalamus (15), gray thalamus (12) …; the ones with e004 higher are few in every region (≤ 9).

## 5
- Volume-weighted both models get the same share right (88.6 % same label on all_gaussians for both; 84.8 vs 84.6 %
  on 20l_gaussians): the difference is in the small structures. Each structure weighted equally: same label e005
  37.2 % vs e004 31.8 % (all_gaussians), 34.4 vs 29.6 % (20l_gaussians); e004 sends more to other regions (33.2 vs
  29.6 %).
- **e004 confuses pons and brainstem WM with the pontine nucleus on these images**: pons → pontine nucleus 37 %
  (pons right 39 %), brainstem WM → pontine nucleus 41 % (right 49 %); e005: 17 % and 18 %. Midbrain → pons 16 %
  with e004. Alveus → forebrain WM 34 % with e004 (alveus right 24 %; e005 39 % right).
- Same-label % by region: e004 below e005 most in white brainstem nuclei (36.0 vs 55.5 %), SN + STN + RN (43.2 vs
  54.5 %) and hippocampal WM (13.0 vs 24.1 %); e004 above e005 on CSF (83.1 vs 79.6 %).

## 6
- Median-Δ images: all_gaussians synth_00095 (T1; Dice e005 0.349, e004 0.309), 20l_gaussians synth_00690 (PD;
  0.308, 0.269). The two predictions differ mostly on borders between fine nuclei; large structures agree.
- synth_00095, % of the region's voxels with the same fine label (e005 / e004): thalamus 48.9 / 46.9, brainstem
  68.7 / 62.9, hippocampus 46.7 / 35.3. Inferior cerebellar peduncle 0.665 vs 0.292, pons 0.610 vs 0.413, alveus
  0.537 vs 0.395 (Dice e005 vs e004); e004 higher on medial pulvinar (0.746 vs 0.611) and SN compact (0.429 vs 0.314).

## 7
- Image where e005 is most above e004: synth_00390 (all_gaussians, T1), Dice 0.332 vs 0.258 (Δ −0.074).
- There e004 nearly loses the brainstem white structures: superior cerebellar peduncle 0.069 (e005 0.794), inferior
  cerebellar peduncle 0.040 (0.760), brainstem WM 0.161 (0.791), inferior olive 0.051 (0.645). The structures where
  e004 is higher in this image differ by ≤ 0.11 (optic nerve 0.878 vs 0.764).
