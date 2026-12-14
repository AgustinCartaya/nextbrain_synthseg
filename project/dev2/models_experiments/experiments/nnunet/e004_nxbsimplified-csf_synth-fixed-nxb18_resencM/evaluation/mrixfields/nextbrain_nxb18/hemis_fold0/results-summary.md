# e004 → nxb18 (hemis_fold0) on MRIxFields 7T vs NextBrain — evaluation summary

2026-12-03. **Prediction:** e004 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space) fold 0. It was
run on each hemisphere image separately (SuperSynth midsagittal cut, non-brain tissue removed) and merged (left wins
on overlap). The raw output (`predictions/mrixfields/hemis_fold0`) was then mapped to nxb18 with
`mappings/nextbrain_to_nxb18.yaml` (`predictions/mrixfields/hemis_fold0_nxb18`, ventricles 50 → 17, CSF 24 → 18).
**7T only:** FLAIR 104, T1w 255, T2w 101 = 460 cases, none missing (`results/missing.csv` empty).

**Reference:** NextBrain mapped to the 16 nxb16 structures (`data/real/mrixfields/gt/nextbrain/nxb16`). NextBrain is an
automatic method run per contrast, so "better" means "agrees more with NextBrain". It has no ventricle / CSF label, so
a predicted 17 / 18 counts as "not that structure".

Commands: `run.sh` (→ `results/`, `eval_7T.log`, `meta.json`). Figures: `python make_results_visual.py`, then execute
`results-visual.ipynb` (env `nxb`). Code used: `meta/code-snapshot/`.
Elsewhere: all 230 nxbsimplified structures → `../../nextbrain_nxbsimplified/hemis_fold0/`.

## 1. Mean Dice over the 16 structures

| Contrast | n | Dice mean ± std | median | min | `sub-P*` mean | `sub-R*` mean | mean abs. rel. volume error |
|---|---|---|---|---|---|---|---|
| T1w | 255 | **0.637 ± 0.013** | 0.637 | 0.584 | 0.635 | 0.637 | 38.2 % |
| FLAIR | 104 | 0.605 ± 0.019 | 0.604 | 0.556 | 0.622 | 0.601 | 34.2 % |
| T2w | 101 | 0.604 ± 0.020 | 0.606 | 0.528 | 0.617 | 0.601 | 35.6 % |

The volume error is large because of the small structures (gray brainstem nuclei, white hypothalamus, cerebellar other).

## 2. Per structure: mean Dice (median relative volume difference vs NextBrain)

| # | Structure | T1w | FLAIR | T2w |
|---|---|---|---|---|
| 1 | White Matter | 0.926 (+4 %) | 0.851 (−2 %) | 0.833 (+6 %) |
| 2 | Gray Matter | 0.854 (+8 %) | 0.779 (−2 %) | 0.792 (+6 %) |
| 3 | Cerebellum WM | 0.759 (+23 %) | 0.663 (−6 %) | 0.712 (−11 %) |
| 4 | Cerebellum GM | 0.823 (−12 %) | 0.804 (−9 %) | 0.823 (−2 %) |
| 5 | Caudate + Accumbens | 0.849 (−2 %) | 0.748 (+14 %) | 0.798 (+9 %) |
| 6 | Putamen | 0.847 (−8 %) | 0.789 (+5 %) | 0.802 (−4 %) |
| 7 | White Thalamus | 0.730 (−9 %) | 0.658 (−5 %) | 0.679 (−3 %) |
| 8 | Gray Thalamus | 0.727 (+1 %) | 0.641 (−3 %) | 0.676 (−7 %) |
| 9 | Pallidum | 0.784 (−20 %) | 0.872 (−15 %) | 0.817 (−16 %) |
| 10 | SN + STN + Red Nucleus | 0.545 (+33 %) | 0.651 (+17 %) | 0.653 (+14 %) |
| 11 | Gray Brainstem nuclei | 0.287 (+237 %) | 0.258 (+210 %) | 0.272 (+226 %) |
| 12 | White Brainstem nuclei | 0.566 (−28 %) | 0.516 (−19 %) | 0.554 (−28 %) |
| 13 | Gray Hypothalamus | 0.636 (+18 %) | 0.595 (+15 %) | 0.593 (+19 %) |
| 14 | White Hypothalamus | 0.380 (+108 %) | 0.328 (+96 %) | 0.316 (+101 %) |
| 15 | Cerebellar Other | 0.126 (−79 %) | 0.247 (−68 %) | 0.077 (−84 %) |
| 16 | Hippocampal WM | 0.351 (+3 %) | 0.279 (+12 %) | 0.274 (−17 %) |

- Large structures agree well (WM 0.83–0.93, GM 0.78–0.85, caudate / putamen / pallidum 0.75–0.87).
- **Brainstem:** 38–41 % of NextBrain's white brainstem nuclei are labeled gray (mostly `pons`, then hindbrain WM and
  midbrain), so the gray nuclei are about 3.2–3.4 times NextBrain's volume.
- **Cerebellar other** is almost not predicted: 78–92 % of it is labeled cerebellum WM. White hypothalamus is about
  twice NextBrain's volume; about half of hippocampal WM is labeled GM.

## 3. Ventricles and CSF against NextBrain (`results/per-case_csf.csv`, medians over cases)

| | T1w | FLAIR | T2w |
|---|---|---|---|
| ventricles predicted | 24.9 mL | 26.7 mL | 25.7 mL |
| ventricles on NextBrain tissue | 9 % | 25 % | 21 % |
| CSF predicted | 178.9 mL | 168.6 mL | 157.3 mL |
| CSF on NextBrain tissue | 13 % | 37 % | 12 % |

- Ventricles on tissue lie on the periventricular WM (82–85 % in the representative subject). CSF on tissue lies on
  the cerebellar and cerebral cortex.
- The labeled brain (16 structures) is +5.0 % (T1w), +5.1 % (T2w) and −1.9 % (FLAIR) vs NextBrain. The extra tissue is
  mostly GM on NextBrain background (pial side).

## 4. Worst cases

T1w `sub-R0911` 0.584, `sub-R0826` 0.588, `sub-R0986` 0.588; FLAIR `sub-R0757` 0.556, `sub-R0804` 0.559,
`sub-R0821` 0.562; T2w `sub-R0821` 0.528, `sub-R0757` 0.539, `sub-R0755` 0.555. Mostly enlarged ventricles, where the
ventricle label spreads into the periventricular WM. `sub-R0821` T2w also has a dark lower half (B1 inhomogeneity).

## Caveats

- Fold 0 only, 7T only. The hemisphere images are skull-stripped with the SuperSynth mask.
- The model predicts 233 labels; these numbers are after merging to nxb18, so errors between fine structures of the
  same nxb18 group do not count here (see `../../nextbrain_nxbsimplified/hemis_fold0/`).
- NextBrain is automatic and has no ventricles / CSF.
