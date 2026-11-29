# e003 vs e001, whole image vs per hemisphere: four methods against NextBrain (nxb16 space)

| method | model | input | folds |
|---|---|---|---|
| `e001_complete` | e001 nxb16 | whole image | ensemble of 5 |
| `e001_hemis` | e001 nxb16 | each hemisphere, merged | fold 0 |
| `e003_complete` | e003 nxb18 (nxb16 + ventricles + CSF) | whole image | ensemble of 5 |
| `e003_hemis` | e003 nxb18 | each hemisphere (skull-stripped), merged | fold 0 |

All scored on the same 16 nxb16 structures against NextBrain, paired per case: 948 cases (3T: FLAIR 163, T1w 163,
T2w 162; 7T: FLAIR 104, T1w 255, T2w 101). For e003, predicted ventricles / CSF count as "not that structure".
Written 2026-11-27. No evaluation was re-run: `rank.py` reads the four existing `per-case.csv`.

Commands: `run.sh` (`evaluation/code/rank.py` → `results/rank_nxb16_*.csv`, log `rank.log`); figures:
`python make_results_visual.py` then execute `results-visual.ipynb` (env `nxb`; image | NextBrain | the four methods).
Variant vs variant in more detail:
`experiments/nnunet/e00{1,3}_*/evaluation/mrixfields/nextbrain_*/_comparisons/hemis_fold0_vs_complete_ens5/`.
This folder replaces the two pair comparisons `e003_complete_ens5_vs_e001_complete_ens5/` and
`e003_hemis_fold0_vs_e001_complete_ens5/` (removed 2026-11-27, their results are a subset of these; rules and procedures: `ORGANIZATION.md`). Their volume / voxel findings are in "From the pair comparisons" below.

## Ranking

| # | method | mean Dice (6 conditions, equal weight) | worst condition | 5th pct. of cases | mean rank per case | best in % of cases | conditions won | structure × condition cells won |
|---|---|---|---|---|---|---|---|---|
| 1 | **`e003_hemis`** | **0.642** | 0.620 (T2w 7T) | 0.596 | 1.02 | 97.9 % | 6 / 6 | 51 / 96 |
| 2 | `e003_complete` | 0.614 | 0.589 (T2w 7T) | 0.549 | 2.58 | 0.1 % | 0 | 27 |
| 3 | `e001_hemis` | 0.601 | 0.548 (T2w 3T) | 0.503 | 2.87 | 1.9 % | 0 | 12 |
| 4 | `e001_complete` | 0.581 | 0.505 (T2w 3T) | 0.457 | 3.53 | 0.1 % | 0 | 6 |

## Mean Dice of the 16 structures per condition

| | T1w 3T | T1w 7T | FLAIR 3T | FLAIR 7T | T2w 3T | T2w 7T |
|---|---|---|---|---|---|---|
| `e001_complete` | 0.628 | 0.641 | 0.611 | 0.594 | 0.505 | 0.508 |
| `e001_hemis` | 0.627 | 0.644 | 0.618 | 0.613 | 0.548 | 0.552 |
| `e003_complete` | 0.641 | 0.643 | 0.606 | 0.602 | 0.602 | 0.589 |
| **`e003_hemis`** | **0.664** | **0.668** | **0.637** | **0.636** | **0.629** | **0.620** |

Friedman p < 1e-50 in every condition. `e003_hemis` beats each other method in every condition (paired Wilcoxon,
Holm-adjusted p < 0.01; 98.8–100 % of the cases, 89 % vs `e001_hemis` on FLAIR 3T). Places 2 and 3 depend on the
contrast: `e003_complete` > `e001_hemis` on T1w 3T (+0.014) and T2w (+0.054 / +0.037), `e001_hemis` > `e003_complete`
on FLAIR (+0.012 / +0.012), tie on T1w 7T (p = 0.13).

## Findings

1. **`e003_hemis` is the clear winner**: best in all six conditions, in 928 / 948 cases, with the smallest spread
   (per-case std 0.012–0.035) and the best worst cases (T2w minimum 0.445 vs 0.152 for `e001_complete`).
2. **The two changes add up.** Going from `e001_complete`: the hemisphere input alone (`e001_hemis`) +0.020, the
   ventricle / CSF labels alone (`e003_complete`) +0.033, both (`e003_hemis`) +0.061 (mean of six conditions). The
   ventricle / CSF labels matter most on T2w (+0.08 to +0.10); the hemisphere input matters most for the midline
   structures (thalamus, hypothalamus, brainstem) and on FLAIR.
3. **Where the method matters per structure** (mean of the six conditions vs `e001_complete`): caudate + accumbens
   +0.17 / +0.18 for both e003 methods (−0.06 for `e001_hemis`: frontal horn labeled caudate); gray thalamus +0.15 and
   white hypothalamus +0.25 for `e003_hemis`; GM / WM +0.04 to +0.05 for both e003 methods. The large structures are
   about equal in all four (margins ≤ 0.02).
4. **Exceptions**: FLAIR 3T `sub-P*` (20 thick-slice scans), where `e001_hemis` 0.629 > `e003_hemis` 0.620 >
   `e001_complete` 0.606 > `e003_complete` 0.568 (18 of the 20 cases where `e003_hemis` is not the best; losses on gray
   hypothalamus, white brainstem nuclei, SN/STN/RN, caudate). Per structure, `e001_hemis` is best for the brainstem
   nuclei and SN/STN/RN on FLAIR, `e003_complete` for cerebellum / putamen / pallidum (by ≤ 0.02).
5. **Volume accuracy ranks differently**: `e003_complete` has the lowest volume error in every condition (mean of the
   per-structure median |error| 29–34 % vs 35–39 % for `e003_hemis`), because `e003_hemis` over-segments the gray
   brainstem nuclei (252 % vs 149 %) and the white hypothalamus (52 % vs 39 %). On the other structures `e003_hemis`
   is as good or better (caudate 7 %, GM 7 %, gray thalamus 10 %). For volumetry of the brainstem nuclei /
   hypothalamus, `e003_complete` is preferable.
6. **No gain from combining the methods**: choosing the best method per case (oracle) adds ≤ 0.001; taking each
   structure from its best method adds at most +0.004 to +0.008 (upper bound). The remaining headroom is in the model
   (gray brainstem nuclei ~0.25, cerebellar other, hippocampal WM, white hypothalamus ≤ 0.46 for every method).

## From the pair comparisons (e003 vs `e001_complete`, removed 2026-11-27)

Volume and voxel-level checks done in the two pair notebooks (2026-11-26), not recomputed by `rank.py`:

- **T2w ventricle filling is fixed by both e003 methods.** T2w median caudate volume (3T / 7T): NextBrain 9.3 / 8.5 mL,
  `e001_complete` 20.6 / 16.9, `e003_complete` 9.2 / 9.4, `e003_hemis` 9.1 / 9.3. Median volume error on T2w 3T for
  `e003_complete`: caudate +125 % → −1 %, GM +54 % → +10 %.
- **The extra cortex rim of e001 becomes CSF** in e003: T1w 3T GM volume +24 % → +12 % (`e003_complete`).
- **Worst e001 T2w cases** (`sub-R0411`, `sub-R0345`, `sub-R0370`): tissue predicted on NextBrain background drops from
  370–560 mL (`e001_complete`) to 140–180 mL (`e003_complete`) and 120–175 mL (`e003_hemis`); `e003_hemis` labels more of
  the enlarged ventricles as ventricle (76 vs 59 mL in `sub-R0411`, 90 vs 65 mL in `sub-R0370`). What remains is mostly
  the CSF / cortex rim (NextBrain has no CSF label).
- **FLAIR 3T `sub-P*` with `e003_complete`**: all 20 worse than `e001_complete` (−0.038; white brainstem nuclei −0.12,
  SN/STN/RN −0.11, white hypothalamus −0.15, gray thalamus −0.08). In `sub-P0008` it labels the NextBrain white
  brainstem as WM 18 %, GM 10 %, cerebellum GM 10 % (`e001_complete`: 83 % brainstem). `e003_hemis` does not show it
  (+0.014 vs `e001_complete`, 19 / 20; `sub-P0015`: 88 % brainstem vs 80 %). See also `studies/2026-11_nxb18-brainstem-problem/`.
- **Gray thalamus volume** with `e003_hemis`: median error −20 to −52 % (`e001_complete`) → −17 to +1 %.
- **`sub-R0821` (T2w 7T, B1 inhomogeneity)**: `e003_complete` improves the upper half (0.29 → 0.46) but the brainstem /
  cerebellum in the dark lower half stay wrong.
- Synthetic CV Dice on the 16 shared labels is slightly lower for e003 (0.819 vs 0.829), yet e003 is much better on real
  T2w: the ventricle / CSF labels matter more on real data than the CV suggests.

## Decision

- **Use `e003_hemis`** as the method for nxb16-space segmentation of MRIxFields-like data: best Dice everywhere, most
  robust on hard cases (enlarged ventricles, T2w, thick-slice FLAIR brainstem).
- Costs / caveats: it needs SuperSynth for every image (hemisphere split + skull stripping) and two predictions per
  image; it uses fold 0 only, so a 5-fold ensemble per hemisphere would probably be better still (untested).
- `e003_complete` remains the choice when SuperSynth cannot be run, and for volumes of the brainstem nuclei /
  hypothalamus. The e001 methods have no advantage left except on FLAIR 3T thick-slice scans (`e001_hemis`, +0.009).
- Not separated yet (same caveat as the pair comparisons): hemisphere split vs skull stripping vs fold 0. Worth
  testing: e003 fold 0 on the whole image, e003 on skull-stripped whole images, and e003 5-fold per hemisphere.

## Caveats

- NextBrain is an automatic reference run independently per contrast; "better" means "agrees more with NextBrain".
- The ranking weights each condition equally (the 7T T1w condition has 255 cases, FLAIR 7T 104).
- Dice is the mean over 16 structures of very different sizes; small structures weigh as much as WM.
