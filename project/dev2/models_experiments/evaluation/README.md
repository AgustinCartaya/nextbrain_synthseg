# Evaluation

`code/` is the only copy of the evaluation code (env `nxb`). It reads predictions of
`experiments/<family>/<exp>/predictions/<test_set>/<variant>/` and writes the results of each
experiment in `experiments/<family>/<exp>/evaluation/<test_set>/<gt>/<variant>/results/`.
This folder (`evaluation/<test_set>/<label_space>/`) holds what compares **several** experiments:
rankings and paired comparisons, in the label space they share.

| script | what |
|---|---|
| `evaluate_nextbrain.py` | vs NextBrain on the 16 nxb16 structures (`--label_space nxb16` or `nxb18`; nxb18 also writes `per-case_csf.csv`) → folder `nextbrain_<space>` |
| `evaluate_supersynth.py` | vs SuperSynth: `--protocol nxbsupersynth` (18 structures) or `ventricles-csf` (nxb18 labels 17/18) → folder `supersynth_<protocol>` |
| `compare.py` | paired comparison of two per-case.csv (Dice difference, % improved, Wilcoxon) |
| `rank.py` | ranking of N per-case.csv on the same cases (rank per case, Friedman, pairwise Wilcoxon + Holm, ranking table) |
| `leaderboard.py` | quick table of every evaluation (globs every experiment); run on demand, output not kept (removed 2026-11-27: the notebooks / `rank.py` show it) |
| `evalcommon.py` | shared helpers (case matching, metrics, tables, meta.json) |

```bash
conda activate nxb; cd evaluation/code
python evaluate_nextbrain.py --exp e001_nxb16_synth-fixed-nxb16_resencM --variant complete_ens5 --workers 48
python evaluate_supersynth.py --protocol ventricles-csf --exp e003_nxb18_synth-fixed-nxb18_resencM --variant hemis_fold0
python compare.py --gt nextbrain_nxb16 --ref e001_nxb16_synth-fixed-nxb16_resencM/complete_ens5 --ref_name nxb16 \
    --cand <per-case.csv or exp/variant> --cand_name nxb18 --out_dir <comparison>/results --prefix compare_nxb16
python leaderboard.py      # optional quick look; do not keep the csv
```

Each evaluation / comparison leaf has a `run.sh` with the exact command that produced it.

Current content:

```
mrixfields/
  nxb16/          common space of e001 (nxb16) and e003 (nxb18) on NextBrain
    e003_vs_e001/                                the four methods (e001 / e003 x complete_ens5 / hemis_fold0) ranked
```
(comparisons inside one experiment: `<exp>/evaluation/<test_set>/<gt>/_comparisons/`).

Before the reorganization (2026-11-26) each evaluation folder had its own copy of `evaluate.py`;
those copies are kept in `<leaf>/meta/code-snapshot/`.
