Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-11-26
from the executed notebook.

## 1
- Mean Dice of the 16 structures: T1w 0.641 / 0.643 (3T / 7T), FLAIR 0.606 / 0.602, T2w 0.602 / 0.589. The three
  contrasts are within 0.05 of each other; T1w is the best and tightest (min 0.51 at 3T, 0.56 at 7T).
- `R` and `P` behave the same on T1w. On T2w the 142 3T `sub-R*` cases spread down to 0.34 (median 0.602 vs 0.648 for
  `P`); the worst cases are in section 8.
- **FLAIR 3T `sub-P*` is the lowest group** (mean 0.568, all 20 cases ≤ 0.61, while FLAIR 3T `sub-R*` has 0.612). These
  are thick-slice scans; section 6 shows their brainstem.
- Same 20 `P` subjects at 3T and 7T: FLAIR is better at 7T in 19 / 20 (+0.055, because FLAIR 3T `P` is low), T1w is
  the same (−0.006), and **T2w is lower at 7T in all 20** (−0.035).

## 2
- Large structures agree well: WM 0.84–0.93, GM 0.80–0.86, cerebellum GM 0.86–0.91, caudate / putamen / pallidum
  0.74–0.90. Their volumes are within ±16 % except cerebellum WM on T2w 3T (−20 %) and caudate on FLAIR 7T (+21 %);
  GM is +10–12 % on T1w / T2w.
- **Thalamus:** white thalamus too large (+10 to +40 %) and gray thalamus too small (−25 to −39 %): 29–44 % of NextBrain
  gray thalamus is labeled white thalamus.
- **Brainstem:** gray and white brainstem nuclei are exchanged in about a third of the voxels in both directions;
  the gray nuclei are 2–3 times NextBrain's volume (+114 to +179 %), the white ones 27–35 % smaller (section 6).
- **Small structures** (white hypothalamus, cerebellar other, hippocampal WM) have Dice < 0.4: cerebellar other
  goes to cerebellum WM (64–94 %), hippocampal WM to GM (46–76 %), white hypothalamus to WM / gray hypothalamus (section 9).
- Columns 17–18 take little of any NextBrain structure: CSF takes 4–11 % of cerebellum GM and up to 7 % of GM, ventricles
  up to 12 % of hippocampal WM (T2w) and up to 6 % of caudate. Row 0 is 95–97 % background: the CSF / ventricles that nxb18
  predicts on NextBrain background are a small fraction of the whole background.

## 3
- On T1w / FLAIR the two segmentations look alike; the differences are at the pial surface (nxb18 cortex slightly
  thicker, then a CSF rim in navy), in the brainstem and in the small structures.
- The ventricles are labeled as ventricles (red) in all three contrasts and are empty in NextBrain, so they count as
  background and do not create disagreement in the 16 structures.
- In the mid-sagittal slice (interhemispheric fissure) nxb18 labels medial cortex and CSF where NextBrain has
  background, so that slice looks much worse than the axial / coronal ones.

## 4
- The labeled brain (16 structures, without ventricles / CSF) is **4–7 % larger than NextBrain's** (FLAIR 7T +1 %).
- 100 % of the extra tissue is NextBrain label 0 (Unknown): NextBrain gives CSF no label, so this is where the two
  disagree on the CSF / tissue border. It is mostly GM (63–89 %), a thin rim along the pial surface and in the sulci.
  On FLAIR part of it is WM (19 %) and brainstem.
- No tissue labels in the ventricles: on T2w the extra tissue is the same rim as on T1w (133 mL vs 110 mL in this subject).

## 5
- nxb18 predicts ~21–26 mL of ventricles and ~160–210 mL of CSF per case (median). 83–96 % of the ventricles and
  80–92 % of the CSF lie on NextBrain background, i.e. where NextBrain also has no tissue.
- **CSF on tissue** (8–12 %, 12–25 mL; FLAIR 7T 20 %, 34 mL) lies on the cortical surface (`ctx-*`) and on the
  cerebellar cortex (molecular / granular layer): the CSF / cortex border is one or two voxels inside NextBrain's.
- **Ventricles on tissue** (4–17 %, 1–4 mL) lie on periventricular WM (`white_matter_of_forebrain`, 58–84 %), most on
  FLAIR (7 mL in this subject), where the ventricles are as dark as the suppressed CSF. No ventricles or CSF inside
  the deep gray nuclei.

## 6
- **Brainstem:** the disagreement is the **ventral pons (basis pontis)**. NextBrain labels it `pons` (580, mapped to
  *white* brainstem nuclei); nxb18 labels it *gray* brainstem nuclei: 3.9 mL (T1w) to 7.2 mL (FLAIR / T2w) per
  subject, 76–89 % of it NextBrain `pons`. This is a difference in how the pons is defined, not an image problem.
- Another 2.6–5.8 mL of NextBrain white brainstem gets neither brainstem label: WM, cerebellum WM and SN/STN/RN at
  the borders. It is largest on FLAIR 3T (5.8 mL, 62 % WM): the representative subject is a thick-slice FLAIR 3T scan.
- **Thalamus:** the gray / white thalamus border differs (part of the gray thalamus is labeled white), but the thalamus
  as a whole matches well.

## 7
- Caudate + accumbens is close to NextBrain in every condition: median volume within ±5 % (FLAIR 7T +21 %, T2w 7T
  +10 %), Dice 0.75–0.87. **No ventricle filling on T2w** (median 9.2 vs 9.3 mL at 3T).
- The nxb18 caudate outside NextBrain's caudate is small (1.8 mL T1w, 2.7 mL T2w in this subject) and lies on the
  neighboring WM (54–69 %) and the ventricle border (NextBrain label 0, 27–41 %). The T2w case at the 90th percentile
  (`sub-R0457`, +11 %) shows the same border, not ventricle filling.

## 8
- The worst 3T cases are the same few `sub-R*` subjects in every contrast: `sub-R0370` and `sub-R0393` (T1w 0.51 /
  0.54, FLAIR 0.48 / 0.44), `sub-R0459`, and on T2w `sub-R0411` (0.34), `sub-R0345` (0.44), `sub-R0370` (0.45).
- All have **enlarged ventricles** (very enlarged in `sub-R0370`, `sub-R0393`, `sub-R0411`) and periventricular
  hyperintensities. nxb18 labels most of the ventricles as ventricles, but leaves tissue labels in parts of them
  (caudate, cerebellum GM, thalamus colors; in `sub-R0459` the left frontal horn is labeled caudate), and the
  brainstem / midbrain below them is labeled wrongly (SN/STN/RN, cerebellum GM). Their volume error is 36–52 %.

## 9
- Below ~2 mL Dice spreads between 0 and 0.7, and per-subject volumes barely track NextBrain (Pearson r: SN/STN/RN,
  brainstem nuclei, white hypothalamus and cerebellar other ≤ 0.7, some conditions ≤ 0).
- NextBrain's *cerebellar other* is scattered small pieces inside the cerebellar WM, which nxb18 labels as cerebellar
  WM; hippocampal WM and white hypothalamus are thin bands that nxb18 mostly gives to the neighboring GM / WM. For
  these structures Dice mostly reflects how each method defines them.

## 10
- Same patterns at 7T on `sub-P0009`: the extra tissue is the rim along the pial surface (60–95 mL), CSF on NextBrain
  tissue 17–33 mL, ventricles on tissue 2–6 mL (FLAIR the highest), and 2–4 mL of NextBrain `pons` labeled gray
  brainstem nuclei.
- Worst 7T T2w cases (none of them has a 7T T1w):
  - `sub-R0821` (0.46) has an **image-quality problem**: the lower part of the image is dark (B1 inhomogeneity), and
    nxb18 labels the brainstem as GM / cerebellum there.
  - `sub-R0757` (0.49) has very enlarged ventricles with tissue labels left in the middle, as the worst 3T cases.
  - `sub-R0755` (0.50) has a darker lower half too, with the brainstem labeled as GM / cerebellum GM.
