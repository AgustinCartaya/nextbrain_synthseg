# Study: nxb18 brainstem problem on FLAIR 3T (2026-11)

**Question.** Why are the FLAIR 3T `sub-P*` scans worse with e003 (nxb18) than with e001 (nxb16),
mainly in the brainstem?
**Material.** e001 and e003 predictions, 6 FLAIR 3T cases re-predicted on modified inputs
(`experiments/`: orig, hemiL, hemiR, csfdark), scores in `experiments/scores.csv`, findings in
`brainstem-problem_findings.ipynb` (generator `make_findings_notebook.py`) and
`nxb18_vs_nxb16_FLAIR_3T_visual.ipynb`; open points `TODO.txt`; `changed.txt`, `claude.txt` = notes.

Moved from `models_training/fixed_tree_training_csf/nxb18_brainstem_problem` (2026-11-26). The
scripts and notebooks now read `data/real/mrixfields` and the experiments (paths adapted, see the
comment at their top). Both notebooks were re-executed on 2026-11-26 with the new paths (the
`results/*.csv` caches were reused); the original executed notebooks are in `meta/`.
