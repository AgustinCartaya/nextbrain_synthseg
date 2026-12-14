# Evaluation of nxb18 predicted per hemisphere (emis)

Same evaluation as `../evaluation/` (whole image, 5 folds), for
`../predictions_emis/fold_0/complete_images/` (fold 0, left / right hemisphere predicted separately and merged).
Scripts are copies of `../evaluation/mrixfields/*` with only the prediction folder changed, except `compare.py`
(paired comparison with `--ref nxb18` = whole image or `--ref nxb16`).

Run (conda env nxb, 2026-11-25):

```
cd mrixfields/nextbrain_nxb18
python evaluate.py --workers 48 > eval_3T_7T.log 2>&1         # 948 cases, 0 errors
python compare.py --ref nxb18 > compare.log; python compare.py --ref nxb16 >> compare.log
python make_results_visual.py                                  # texts from what_we_see.md
jupyter nbconvert --to notebook --execute --inplace results_visual.ipynb

cd ../supersynth_ventricles_csf
python evaluate.py --workers 32 > eval_3T_7T.log 2>&1
```

Results: `mrixfields/nextbrain_nxb18/results_summary.md` (tables + findings), `results_visual.ipynb`;
the CSVs are in `results/` of each folder. Open points: `TODO.txt`.
