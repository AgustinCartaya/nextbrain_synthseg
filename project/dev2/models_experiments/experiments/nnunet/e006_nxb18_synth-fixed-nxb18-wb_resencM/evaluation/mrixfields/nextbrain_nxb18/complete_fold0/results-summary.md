# e006 nxb18 (complete_fold0) on MRIxFields 7T vs NextBrain — evaluation summary

nxb18 = the 16 nxb16 structures + ventricles (17) + CSF (18); **complete_fold0** = e006 fold 0 on the whole image (the
training images are whole brain, so no hemisphere split), no postprocessing. **7T only** (3T not predicted, user
request): 460 cases (FLAIR 104, T1w 255, T2w 101); every case has its prediction and its reference (`missing.csv`
empty), same grid, no resampling. Evaluated 2026-12-08.

Commands: `run.sh` (→ `results/`, `eval_7T.log`); figures: `python make_results_visual.py` then execute
`results-visual.ipynb` (env `nxb`); the notebook shows every point below on real images
(image | NextBrain | nxb18 | disagreement), texts in `what-we-see.md`.

**Reference.** NextBrain (automatic, run separately per contrast), mapped to the 16 nxb16 structures. NextBrain has
no ventricle / CSF label, so a predicted 17 / 18 counts as "not that structure" and ventricles / CSF are only checked
for how much of them lies on NextBrain tissue. Low Dice means "disagrees with NextBrain", not necessarily "wrong".
Ventricles / CSF vs SuperSynth: `../../supersynth_ventricles-csf/complete_fold0/`.

## 1. Mean Dice over the 16 structures (7T)

| Contrast | n | Dice mean ± std | median | min | `sub-P*` median (n) | `sub-R*` median (n) | median abs. volume error |
|---|---|---|---|---|---|---|---|
| T1w | 255 | **0.663 ± 0.013** | 0.663 | 0.616 | 0.664 (20) | 0.663 (235) | 33 % |
| FLAIR | 104 | 0.631 ± 0.022 | 0.634 | 0.570 | 0.655 (20) | 0.629 (84) | 33 % |
| T2w | 101 | 0.632 ± 0.018 | 0.636 | 0.561 | 0.642 (20) | 0.632 (81) | 32 % |

- T1w is the best and tightest; FLAIR and T2w are 0.03 lower. The worst cases are all `sub-R*`.
- The volume error is dominated by the small structures (section 2).

## 2. Per structure: Dice (median relative volume difference vs NextBrain), 7T

| # | Structure | T1w | FLAIR | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.927 (+4 %) | 0.855 (+0 %) | 0.840 (+5 %) |
| 2 | Gray Matter | 0.857 (+8 %) | 0.794 (−6 %) | 0.799 (+9 %) |
| 3 | Cerebellum White Matter | 0.805 (−1 %) | 0.708 (−24 %) | 0.727 (−23 %) |
| 4 | Cerebellum Gray Matter | 0.866 (+5 %) | 0.847 (+1 %) | 0.860 (+10 %) |
| 5 | Caudate and Accumbens | 0.866 (−4 %) | 0.752 (+15 %) | 0.805 (+7 %) |
| 6 | Putamen | 0.862 (−6 %) | 0.810 (−0 %) | 0.817 (−9 %) |
| 7 | White Thalamus | 0.789 (−3 %) | 0.710 (+2 %) | 0.736 (+8 %) |
| 8 | Gray Thalamus | 0.778 (−10 %) | 0.673 (−7 %) | 0.708 (−15 %) |
| 9 | Pallidum | 0.803 (−17 %) | 0.887 (−14 %) | 0.850 (−13 %) |
| 10 | Substantia Nigra and STN and Red Nucleus | 0.581 (+49 %) | 0.648 (+24 %) | 0.683 (+25 %) |
| 11 | Gray Brainstem nuclei | 0.289 (+238 %) | 0.277 (+206 %) | 0.269 (+198 %) |
| 12 | White Brainstem nuclei | 0.565 (−31 %) | 0.498 (−24 %) | 0.554 (−26 %) |
| 13 | Gray hypothalamus | 0.641 (+22 %) | 0.628 (+59 %) | 0.677 (+23 %) |
| 14 | White hypothalamus | 0.413 (+56 %) | 0.385 (+11 %) | 0.416 (+36 %) |
| 15 | Cerebellar Other | 0.205 (−59 %) | 0.325 (−63 %) | 0.089 (−70 %) |
| 16 | Hippocampal White Matter | 0.356 (−3 %) | 0.300 (+7 %) | 0.288 (−12 %) |

- Large structures agree well (WM, GM, cerebellum GM, caudate, putamen, pallidum ≥ 0.75; thalamus 0.67–0.79).
- **Brainstem:** gray nuclei 3–3.4 times NextBrain's volume; 40–44 % of NextBrain's white nuclei (mostly its pons)
  are labeled gray.
- **Cerebellar other** is mostly labeled cerebellum WM (71–89 %); hippocampal WM is half labeled GM (50–55 %).
- Hypothalamus and SN/STN/RN are too large (+11 to +59 %).

## 3. Ventricles and CSF against NextBrain tissue (medians over cases)

| Contrast | ventricles (mL) | on NextBrain tissue | CSF (mL) | on NextBrain tissue |
|---|---|---|---|---|
| T1w | 23.5 | 6 % | 192 | 11 % |
| FLAIR | 23.8 | 19 % | 176 | 32 % |
| T2w | 22.4 | 14 % | 158 | 9 % |

- Ventricles overlap NextBrain tissue mostly at the walls (forebrain WM); on FLAIR a third of the CSF lies on NextBrain
  cortex (dark sulci labeled CSF).

## Caveats
- NextBrain is an automatic method run per contrast; "better" means "agrees more with NextBrain".
- Single fold (fold 0, template case-1 held out), no ensemble.
