Texts shown after each section of results-visual.ipynb (read by make_results_visual.py). Written 2026-12-11
from the executed notebook and checked against results/compare_synthetic_*.csv and both confusion.npz.
e004 fold0 vs e005 fold0 on 50 synthetic case-0 images of nxb-5subj-csf/nxb18/v0 (= e004's generator; template 0 =
case-1 held out by fold 0 in both). Δ = Dice(e004) − Dice(e005): > 0 = e004 higher.

## 1
- Mean Dice of the 232 structures: e004 0.338, e005 0.296 (Δ +0.043): **e004 higher on all 50 images** (Wilcoxon
  over images p = 2e-15). Per-image Δ from +0.003 to +0.088 (median +0.043).
- e004 higher for every generator contrast: T1 +0.050, T2 +0.045, FLAIR +0.042, PD +0.035 (p ≤ 0.008).
- Per structure: e004 higher on 187 (140 with p < 0.05 over images), e005 higher on 40 (16 with p < 0.05).
- Mirror of the nxbsimplified-tree comparison (e005 higher there by 0.041 / 0.037): each model has the higher Dice,
  by about 0.04, on images of its own generator.

## 2
- e004 higher in every size group: < 0.064 mL 0.210 vs 0.175 (Δ +0.035; e004 higher on 48/50 images), 0.064–0.64 mL
  0.485 vs 0.425 (+0.060; 50/50), > 0.64 mL 0.704 vs 0.673 (+0.030; 44/50).
- Structures e004 higher / e005 higher: 104 / 29, 68 / 8, 15 / 3. The largest gap is in the medium structures, as on
  the nxbsimplified-tree images (there in e005's favour).

## 3
- e004 higher in 17 of 18 regions. Largest: gray brainstem nuclei +0.117, cerebellar other (deep cerebellar nuclei)
  +0.112, white brainstem nuclei +0.112, SN / STN / red nucleus +0.104, hippocampal WM +0.069, white hypothalamus
  +0.067.
- About equal (|Δ| < 0.01): cerebellum GM (−0.004, e005 higher by a hair), ventricles +0.004, cerebellum WM +0.004,
  CSF +0.007, gray hypothalamus +0.009.

## 4
- e004 higher, largest: inferior cerebellar peduncle 0.623 vs 0.190, inferior olive 0.661 vs 0.317, SN compact 0.500
  vs 0.229, facial nucleus 0.743 vs 0.489, diagonal band 0.308 vs 0.135, mammillothalamic tract 0.302 vs 0.150,
  pons 0.602 vs 0.466 (all p < 0.001).
- e005 higher: only the inferior pulvinar clearly (0.227 vs 0.151, Δ −0.075, e005 higher on 86 % of the images);
  the next ones are within 0.02 (body of caudate, lateral olfactory area, rostral VL).
- Structures with p < 0.05 by region: e004 higher 34 of 66 in gray matter, 24 of 37 in white thalamus, 18 of 29 in
  gray thalamus; e005 higher at most 6 in any region.

## 5
- Same label, mean over structures: e004 37.1 %, e005 32.6 %; another region: e004 26.5 %, e005 31.8 %.
  Volume-weighted both about equal (86.7 % vs 86.3 %): the difference is in the small and medium structures.
- Same-label % higher for e004 most in cerebellar other (+16.7 points), gray brainstem nuclei (+12.3), SN / STN / RN
  (+12.0), white brainstem nuclei (+9.7).
- Pons: right e004 61 %, e005 48 % (e005 sends 18 % to the superior cerebellar peduncle). SN compact: right e004 50 %,
  e005 17 % (e005 sends it to brainstem WM 31 % and midbrain 25 %). Dentate → cerebellar WM: e004 26 %, e005 41 %.

## 6
- Median-Δ image: synth_00165 (T2, 0.90 mm), Dice e005 0.302 → e004 0.346.
- synth_00165: same fine label / stays in region, e005 vs e004: thalamus 44 / 91 % vs 49 / 92 %; brainstem 66 / 94 %
  vs 74 / 96 % (inferior olive e005 0.043, e004 0.702); hippocampus 32 / 80 % vs 37 / 82 %.

## 7
- Smallest Δ: synth_00055 (PD, 1.23 mm), e005 0.272, e004 0.275 (Δ +0.003; e004 still higher). Here e005 is higher on
  some thalamic / hippocampal structures (ventral medial nucleus +0.15, inferior olive +0.13) and e004 on the
  cerebellar peduncles (inferior 0.683 vs 0.047).
- Largest Δ: synth_00040 (T2, 0.53 mm), e005 0.287, e004 0.376 (Δ +0.088): e005 loses small brainstem structures
  (inferior olive and solitary tract 0.000, inferior cerebellar peduncle 0.029, SN compact 0.072; e004 0.59–0.70).
