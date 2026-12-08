# e005 → nxb18 (hemis_fold0) on MRIxFields 7T vs NextBrain — evaluation summary

2026-12-05. **Prediction:** e005 (nnU-Net ResEnc M trained on the 233-label nxbsimplified-csf space, images synthesised
from the nxbsimplified intensity tree) fold 0. It was run on each hemisphere image separately (SuperSynth midsagittal
cut, non-brain tissue removed) and merged (left wins on overlap). The raw output (`predictions/mrixfields/hemis_fold0`)
was then mapped to nxb18 with `libraries/nxb_mappings/mappings/nxb_to_nxb18.yaml`
(`predictions/mrixfields/hemis_fold0_nxb18`, ventricles 50 → 17, CSF 24 → 18).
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
| T1w | 255 | **0.618 ± 0.011** | 0.619 | 0.579 | 0.616 | 0.618 | 39.2 % |
| FLAIR | 104 | 0.591 ± 0.021 | 0.591 | 0.540 | 0.610 | 0.586 | 41.9 % |
| T2w | 101 | 0.592 ± 0.016 | 0.593 | 0.524 | 0.599 | 0.590 | 40.0 % |

For context (not a paired comparison leaf; same cases and reference): e004 (same label space, images from the nxb18
tree) 0.637 / 0.605 / 0.604, e003 (nxb18 trained directly) at 7T 0.668 / 0.636 / 0.620. e005 is 0.012–0.019 below
e004 and lower in 94–99.6 % of the cases.

## 2. Per structure: mean Dice (median relative volume difference vs NextBrain)

| # | Structure | T1w | FLAIR | T2w | Δ Dice vs e004 (T1w / FLAIR / T2w) |
|---|---|---|---|---|---|
| 1 | White Matter | 0.922 (+5 %) | 0.841 (+1 %) | 0.831 (+7 %) | −0.004 / −0.010 / −0.002 |
| 2 | Gray Matter | 0.846 (+10 %) | 0.784 (−3 %) | 0.795 (+5 %) | −0.008 / +0.006 / +0.004 |
| 3 | Cerebellum WM | 0.764 (+30 %) | 0.690 (+10 %) | 0.733 (−4 %) | +0.004 / +0.027 / +0.021 |
| 4 | Cerebellum GM | 0.818 (−14 %) | 0.789 (−19 %) | 0.815 (−12 %) | −0.005 / −0.015 / −0.008 |
| 5 | Caudate + Accumbens | 0.860 (+3 %) | 0.723 (+31 %) | 0.788 (+18 %) | +0.010 / −0.025 / −0.010 |
| 6 | Putamen | 0.859 (−5 %) | 0.772 (−1 %) | 0.802 (−8 %) | +0.012 / −0.016 / −0.001 |
| 7 | White Thalamus | 0.704 (−9 %) | 0.664 (−6 %) | 0.677 (−6 %) | −0.026 / +0.007 / −0.003 |
| 8 | Gray Thalamus | 0.691 (+6 %) | 0.644 (+2 %) | 0.675 (−1 %) | −0.036 / +0.003 / −0.001 |
| 9 | Pallidum | 0.768 (−22 %) | 0.828 (−26 %) | 0.818 (−18 %) | −0.017 / −0.045 / +0.001 |
| 10 | SN + STN + Red Nucleus | 0.535 (+46 %) | 0.606 (+19 %) | 0.630 (+27 %) | −0.010 / −0.045 / −0.023 |
| 11 | Gray Brainstem nuclei | 0.239 (+213 %) | 0.205 (+229 %) | 0.214 (+247 %) | −0.048 / −0.052 / −0.057 |
| 12 | White Brainstem nuclei | 0.561 (−25 %) | 0.478 (−20 %) | 0.502 (−27 %) | −0.005 / −0.038 / −0.052 |
| 13 | Gray Hypothalamus | 0.587 (+38 %) | 0.543 (+46 %) | 0.554 (+39 %) | −0.050 / −0.052 / −0.039 |
| 14 | White Hypothalamus | 0.368 (+90 %) | 0.286 (+120 %) | 0.295 (+107 %) | −0.012 / −0.041 / −0.021 |
| 15 | Cerebellar Other | 0.083 (−84 %) | 0.344 (−51 %) | 0.072 (−77 %) | −0.043 / +0.097 / −0.005 |
| 16 | Hippocampal WM | 0.288 (+21 %) | 0.255 (+26 %) | 0.274 (−14 %) | −0.063 / −0.023 / −0.000 |

- Large structures agree well (WM 0.83–0.92, GM 0.78–0.85, caudate / putamen / pallidum 0.72–0.86).
- **Brainstem:** 35–45 % of NextBrain's white brainstem nuclei are labeled gray (mostly `pons`, then white matter of
  brainstem and midbrain), so the gray nuclei are 3.1–3.4 times NextBrain's volume. Same pattern as e004 (38–41 %).
- **Cerebellar other** is almost not predicted on T1w / T2w (92–95 % labeled cerebellum WM); FLAIR 0.34 (69 %).
  The hypothalamus is too large (white about twice); about half of hippocampal WM is labeled GM.
- The e004 drops are concentrated in the small deep structures (brainstem, hypothalamus, hippocampal WM, thalamus on
  T1w); the large structures (1–9) change by ≤ 0.036 except pallidum on FLAIR (−0.045).

## 3. Ventricles and CSF against NextBrain (`results/per-case_csf.csv`, medians over cases)

| | T1w | FLAIR | T2w |
|---|---|---|---|
| ventricles predicted | 24.9 mL | 28.9 mL | 25.3 mL |
| ventricles on NextBrain tissue | 9 % | 28 % | 21 % |
| CSF predicted | 169.4 mL | 164.5 mL | 161.7 mL |
| CSF on NextBrain tissue | 12 % | 32 % | 13 % |

- Ventricles on tissue lie on the periventricular WM (84–86 % in the representative subject). CSF on tissue lies on the
  cerebellar (36–54 %) and cerebral cortex.
- The labeled brain (16 structures) is +6.1 % (T1w), +4.6 % (T2w) and −1.4 % (FLAIR) vs NextBrain. The extra tissue is
  mostly GM on NextBrain background (pial side).

## 4. Worst cases

T1w `sub-R0911` 0.579, `sub-R1001` 0.581, `sub-R0942` 0.585; FLAIR `sub-R0804` 0.540, `sub-R0791` 0.544,
`sub-R0784` 0.549; T2w `sub-R0821` 0.524, `sub-R0807` 0.553, `sub-R0757` 0.553. Several are also e004's worst cases
(enlarged ventricles; `sub-R0821` T2w has a dark lower half).

## Caveats

- Fold 0 only, 7T only. The hemisphere images are skull-stripped with the SuperSynth mask.
- The model predicts 233 labels; these numbers are after merging to nxb18, so errors between fine structures of the
  same nxb18 group do not count here (see `../../nextbrain_nxbsimplified/hemis_fold0/`).
- NextBrain is automatic and has no ventricles / CSF.
- The e004 / e003 numbers are from their own leaves; there is no paired comparison leaf.
