# e001_nxb18_ref-nnunet-e003, hemis_fold0 on MRIxFields 3T vs NextBrain (2026-12-01)

`models/checkpoint_final.pt` (epoch 1000, fold 0) on each hemisphere image, merged with merge_emis.py
(`predictions/mrixfields/hemis_fold0/run.sh`); evaluation `run.sh` (evaluation/code/evaluate_nextbrain.py,
16 nxb16 structures). 3T only, 488 cases, none missing. Inference resamples 0.5 mm -> 0.4 mm and back as nnU-Net.

Mean Dice over the 16 structures, vs nnU-Net e003 hemis_fold0 (same cases):

| Contrast | n | this experiment | nnU-Net e003 | diff |
|---|---|---|---|---|
| T1w   | 163 | 0.667 ± 0.016 | 0.664 ± 0.018 | +0.004 |
| FLAIR | 163 | 0.640 ± 0.020 | 0.637 ± 0.022 | +0.003 |
| T2w   | 162 | 0.630 ± 0.031 | 0.629 ± 0.035 | +0.000 |

Per structure within ±0.03 of nnU-Net (all large structures within ±0.006). Larger differences: white brainstem
nuclei +0.01/+0.02, gray hypothalamus +0.02 (T1w, FLAIR), pallidum +0.027 T2w / −0.017 T1w, white hypothalamus
−0.026/−0.037 (T2w, FLAIR), cerebellar other −0.030 (T2w), hippocampal WM +0.029 (FLAIR).
