"""Writes brainstem-problem_findings.ipynb (run it afterwards with jupyter nbconvert --execute, env nxb)."""
# Paths adapted to models_experiments/ by the reorganization of 2026-11-26.
import nbformat as nbf
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Why nxb18 segments the brainstem badly on MRIxFields

**Short answer.** The CSF labels did not change the brainstem itself (same labels, same colour weights, same
plans, same synthetic CV Dice). What changed is a **cue that only exists because the training images are single
hemispheres**:

* The 5 templates are one hemisphere with a **half brainstem**, cut flat at the midline.
* In **nxb16** brain tissue touches the background on *every* surface, so the cut face is nothing special.
* In **nxb18** the CSF / ventricle labels cover almost every surface; tissue touches background directly
  **almost only at the midline cut** (brainstem, diencephalon, corpus callosum). The brainstem's cut face alone is
  ~40 % of all tissue–background contact (CSF was also barely added around the rest of the brainstem). So nxb18
  learns strongly that *the brainstem is the tissue that touches background and ends at a flat medial face*.
* MRIxFields images are **whole brains**. At the true midline there is brainstem on both sides, no edge. nxb18
  splits the brainstem along the midline and labels a strip of WM / GM / cerebellum there (midline recall
  0.1–0.5 vs ~0.9 for nxb16).
* The effect is strong on the **P site** (FLAIR brainstem ≈ iso-intense with WM, weak CSF suppression: the net
  relies more on shape/context there) and small on the R site.

**Test.** Give the net a single hemisphere (other half set to 0, as in training). nxb18 then segments the brainstem
as well as nxb16 (Dice 0.74–0.84, midline recall ~0.93). Stitching the left-half and right-half predictions gives
a whole-brain segmentation with brainstem Dice 0.75–0.83 on cases where the normal prediction gave 0.52–0.64.

Sections: 1 what changed · 2 the failure in numbers · 3 where it fails (midline) · 4 why the P site ·
5 hemisphere experiment · 6 mechanism in the templates · 7 side findings · 8 what to do.

Kernel: conda env `nxb`. Heavy steps cache CSVs in `results/`; the experiment predictions are in `experiments/`
(`make_inputs.py`, `predict.py`, `score.py`; fold 0 only).
""")

code(r"""
import sys, json, glob
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

HERE = Path.cwd()                                         # .../fixed_tree_training_csf/nxb18_brainstem_problem
ME = HERE.parents[1]                                      # models_experiments (HERE = studies/<study>)
DEV2 = ME.parent
E16, E18 = ME / 'experiments/nnunet/e001_nxb16_synth-fixed-nxb16_resencM', ME / 'experiments/nnunet/e003_nxb18_synth-fixed-nxb18_resencM'
TEST = ME / 'data/real/mrixfields'
GT = TEST / 'gt/nextbrain/nxb16/FLAIR/3T'                                               # NextBrain -> nxb16 labels
P16 = E16 / 'predictions/mrixfields/complete_ens5/FLAIR/3T'
P18 = E18 / 'predictions/mrixfields/complete_ens5/FLAIR/3T'                              # labels 0..18 (= raw values)
IMG = TEST / 'images/complete/FLAIR/3T'
OUTS = DEV2 / 'simplified_trees_and_labels/data/outputs'
RES = HERE / 'results'; RES.mkdir(exist_ok=True)
EXP = HERE / 'experiments'
BS = [11, 12]                                             # gray + white brainstem nuclei
cases = sorted(p.name[:-7] for p in P18.glob('sub-*.nii.gz'))
print(len(cases), 'FLAIR 3T cases with an nxb18 prediction')
""")

md(r"""
## 1. What changed between nxb16 and nxb18

* Grouping (`nextbrain_to_nxb18.yaml`) = nxb16 grouping + `Ventricles: [50]` + `CSF: [24]`. Brainstem classes 11/12 unchanged.
* Colour weights (`GMM_weights.yaml`): identical for the 16 classes, plus an 8th colour `CSF` for 17 and 18.
* nnU-Net plans: identical except the intensity statistics (patch 128×192×96, 0.4 mm, ResEnc M).
* Generator config: the background is replaced by CSF / ventricles in the morphology pairs, **except
  `["background", "pons_l3"]`** (see section 7).

The template label maps are identical except background → 17 / 18:
""")

code(r"""
def template_diff(c):
    A = np.asarray(nib.load(OUTS / f'nxb16/labels/case-{c}.nii.gz').dataobj)
    B = np.asarray(nib.load(OUTS / f'nxb18/labels/case-{c}.nii.gz').dataobj)
    ch = A != B
    pairs, n = np.unique(np.stack([A[ch], B[ch]], 1), axis=0, return_counts=True)
    return {'case': f'case-{c}', **{f'{o}->{nn}': int(k) for (o, nn), k in zip(pairs, n)},
            'brainstem voxels equal': bool(((np.isin(A, BS)) == (np.isin(B, BS))).all())}
with ProcessPoolExecutor(5) as ex:
    display(pd.DataFrame(list(ex.map(template_diff, range(1, 6)))))
""")

code(r"""
cv = {}
for n, d in (('nxb16', E16 / 'train'), ('nxb18', E18 / 'train')):
    f = glob.glob(str(d / 'nnUNet_results/*/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres/crossval_results_folds_0_1_2_3_4/summary.json'))[0]
    cv[n] = {int(k): v['Dice'] for k, v in json.load(open(f))['mean'].items()}
cv = pd.DataFrame(cv).sort_index().round(3)
print('Synthetic cross-validation Dice (same task on synthetic data):'); display(cv.loc[[1, 2, 3, 4, 10, 11, 12]])
""")

md(r"""
On synthetic data nxb18 learned the brainstem as well as nxb16 (11: 0.856 vs 0.863, 12: 0.839 vs 0.845).
So the problem is **generalisation to real images**, not the brainstem labels or the training itself.

## 2. The failure on MRIxFields FLAIR 3T (ensemble predictions)
""")

code(r"""
def bs_stats(case):
    g = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj)
    a = np.asarray(nib.load(P16 / f'{case}.nii.gz').dataobj)
    b = np.asarray(nib.load(P18 / f'{case}.nii.gz').dataobj)
    gb = np.isin(g, BS); mid = int(np.median(np.argwhere(gb)[:, 0]))
    x = np.arange(g.shape[0])[:, None, None]; band = np.broadcast_to(abs(x - mid) <= 4, g.shape)   # +-2 mm
    r = {'case': case, 'site': case[4], 'vol_gt_mL': gb.sum() * 0.125 / 1000}
    for n, p in (('16', a), ('18', b)):
        pb = np.isin(p, BS)
        r[f'dice_{n}'] = 2 * (gb & pb).sum() / (gb.sum() + pb.sum())
        r[f'vol_ratio_{n}'] = pb.sum() / gb.sum()
        r[f'recall_midline_{n}'] = (gb & pb & band).sum() / (gb & band).sum()
        r[f'recall_lateral_{n}'] = (gb & pb & ~band).sum() / (gb & ~band).sum()
        h = np.bincount(p[gb].astype(int), minlength=19) / gb.sum()
        for l in (1, 2, 3, 4, 7, 10, 18): r[f'gtBS->{l}_{n}'] = h[l]
    return r

f = RES / 'bs_FLAIR_3T.csv'
if not f.exists():
    with ProcessPoolExecutor(48) as ex: pd.DataFrame(list(ex.map(bs_stats, cases))).to_csv(f, index=False)
bs = pd.read_csv(f)
cols = ['dice_16', 'dice_18', 'vol_ratio_16', 'vol_ratio_18', 'recall_midline_16', 'recall_midline_18', 'recall_lateral_16', 'recall_lateral_18']
display(bs.groupby('site')[cols].mean().round(3).assign(n=bs.groupby('site').size()))
""")

md(r"""
* **P site (20 cases):** brainstem Dice 0.78 → 0.63, volume ratio 0.98 → 0.66. **R site (143):** 0.81 → 0.79.
  The first 20 cases (`BATCH = 0` in `nxb18_vs_nxb16_FLAIR_3T_visual.ipynb`) are exactly the 20 P subjects.
* What the missed brainstem voxels become in nxb18 (mean over cases), mostly WM, GM and cerebellum GM, very little CSF:
""")

code(r"""
lab = {1: 'WM', 2: 'GM', 3: 'cbWM', 4: 'cbGM', 7: 'wThal', 10: 'SN/STN/RN', 18: 'CSF'}
t = pd.DataFrame({f'{net} site {s}': [bs[bs.site == s][f'gtBS->{l}_{net[-2:]}'].mean() for l in lab]
                  for net in ('nxb16', 'nxb18') for s in 'PR'}, index=[f'{l} {n}' for l, n in lab.items()])
display(t.round(3))
display(bs.assign(d=bs.dice_18 - bs.dice_16).sort_values('d')[['case', 'dice_16', 'dice_18', 'vol_ratio_18', 'recall_midline_16', 'recall_midline_18']].head(12).round(2))
""")

md(r"""
## 3. Where it fails: the midline

Recall is computed in a ±2 mm band around the midline (median x of the reference brainstem) and outside it.
In the table above, on the P site nxb18 keeps ~0.6 of the lateral brainstem but only ~0.3 of the midline band;
nxb16 keeps both. The pictures show it as a vertical **seam** that splits the brainstem into two halves:
""")

code(r"""
def show_real(case_list, P18=P18, title18='nxb18'):
    fig, axs = plt.subplots(2 * len(case_list), 4, figsize=(16, 8.4 * len(case_list)))
    for k, case in enumerate(case_list):
        I = np.asarray(nib.load(IMG / f'{case}_0000.nii.gz').dataobj)
        G = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj)
        A = np.asarray(nib.load(P16 / f'{case}.nii.gz').dataobj)
        B = np.asarray(nib.load(P18 / f'{case}.nii.gz').dataobj)
        b = np.argwhere(np.isin(G, BS)); c = b.mean(0).astype(int); lo = b.min(0) - 25; hi = b.max(0) + 25
        for r, (sl, nm) in enumerate([((slice(lo[0], hi[0]), slice(lo[1], hi[1]), c[2] - 10), 'axial'),
                                      ((slice(lo[0], hi[0]), c[1], slice(lo[2], hi[2])), 'coronal')]):
            ax = axs[2 * k + r]
            ax[0].imshow(I[sl].T, origin='lower', cmap='gray'); ax[0].set_title(f'{case} {nm}')
            for j, (L, n) in enumerate([(G, 'NextBrain (nxb16 labels)'), (A, 'nxb16'), (B, title18)]):
                ax[j + 1].imshow(I[sl].T, origin='lower', cmap='gray')
                ax[j + 1].imshow(np.ma.masked_equal(L[sl], 0).T, origin='lower', cmap='tab20', vmin=0, vmax=19, alpha=0.5, interpolation='nearest')
                ax[j + 1].contour(np.isin(L[sl], BS).T, [0.5], colors='r', linewidths=1)
                ax[j + 1].set_title(n + '  (red = brainstem 11+12)')
    for a in axs.flat: a.axis('off')
    plt.tight_layout(); plt.show()
show_real(['sub-P0006_ses-3T_FLAIR', 'sub-R0408_ses-3T_FLAIR'])
""")

md(r"""
## 4. Why mostly the P site: image contrast

Median intensity of each reference structure divided by WM (FLAIR 3T). "bg in mask" = voxels inside the
skull-stripped mask that NextBrain calls background (CSF, mostly).
""")

code(r"""
def intensities(case):
    I = np.asarray(nib.load(IMG / f'{case}_0000.nii.gz').dataobj).astype(float)
    g = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj)
    wm = np.median(I[g == 1]); r = {'case': case, 'site': case[4]}
    for n, l in (('GM', [2]), ('cbWM', [3]), ('cbGM', [4]), ('BS white', [12]), ('BS gray', [11]), ('thalamus', [7, 8])):
        r[n + '/WM'] = np.median(I[np.isin(g, l)]) / wm
    r['bg in mask/WM'] = np.median(I[(g == 0) & (I > 0)]) / wm
    return r
f = RES / 'intensity_FLAIR_3T.csv'
if not f.exists():
    with ProcessPoolExecutor(48) as ex: pd.DataFrame(list(ex.map(intensities, cases))).to_csv(f, index=False)
inten = pd.read_csv(f)
display(inten.groupby('site').median(numeric_only=True).round(2))
""")

md(r"""
* **R site:** the brainstem is clearly brighter than WM (≈1.22–1.26) and CSF is well suppressed (0.40).
  The brainstem can be found from intensity.
* **P site:** brainstem ≈ WM ≈ cerebellar WM (1.00–1.04), GM only 1.11, CSF poorly suppressed (0.60).
  Almost no intensity edge, so the net must use **shape and context**, and that is where the wrong
  "half-brainstem" prior of nxb18 shows (sections 5–6).
* `experiments/inputs/csfdark` (CSF voxels ×0.6, R-like suppression) did **not** help (section 5), so the
  CSF intensity alone is not the cause.

## 5. Experiment: give the network a single hemisphere

`experiments/make_inputs.py` writes copies of 4 bad P cases and 2 R cases. `hemiL` / `hemiR` keep one side of
the midline and set the other to 0, like the synthetic training images. `hemi_merged` = hemiL prediction left of
the midline + hemiR prediction right of it, which gives a whole-brain segmentation again. `csfdark` is described
above. Predictions use **fold 0** of each net (`experiments/predict.py`), so `orig` differs slightly from the
5-fold ensemble. For hemiL/hemiR only the kept half is scored.
""")

code(r"""
sc = pd.read_csv(EXP / 'scores.csv')
order = ['orig', 'hemiL', 'hemiR', 'hemi_merged', 'csfdark']
print('Brainstem Dice'); display(sc.pivot_table(index='case', columns=['cond', 'net'], values='dice')[order].round(2))
print('Brainstem recall in the +-2 mm midline band'); display(sc.pivot_table(index='case', columns=['cond', 'net'], values='recall_midline')[order].round(2))
""")

md(r"""
* With a single hemisphere, nxb18 is as good as nxb16 and the midline recall goes from 0.19–0.52 to ~0.93.
  **The failure is triggered by the second hemisphere**, not by the image contrast or the CSF.
* `hemi_merged` (two half-brain predictions stitched together) gives Dice 0.75–0.83 for nxb18 on all 6 cases,
  as good as nxb16 or better.
* nxb16 (fold 0) also loses the midline on R0340 / R0408 and also recovers with hemispheres. **Both nets** have the
  whole-brain gap; nxb18 just has it much more.
* `csfdark` makes both worse (it changes the image a lot: every non-NextBrain voxel inside the mask is darkened).
  It is not evidence for a CSF-intensity cause.

Visual, P0006 (fold 0): normal prediction vs stitched hemispheres.
""")

code(r"""
case = 'sub-P0006_ses-3T_FLAIR'
G = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj); mid = int(np.median(np.argwhere(np.isin(G, BS))[:, 0]))
x = np.arange(G.shape[0])[:, None, None]
I = np.asarray(nib.load(IMG / f'{case}_0000.nii.gz').dataobj)
preds = {}
for net in ('nxb16', 'nxb18'):
    preds[f'{net} orig (fold 0)'] = np.asarray(nib.load(EXP / f'preds/{net}/orig/{case}.nii.gz').dataobj)
    l = np.asarray(nib.load(EXP / f'preds/{net}/hemiL/{case}.nii.gz').dataobj); r = np.asarray(nib.load(EXP / f'preds/{net}/hemiR/{case}.nii.gz').dataobj)
    preds[f'{net} hemispheres stitched'] = np.where(x <= mid, l, r)
b = np.argwhere(np.isin(G, BS)); c = b.mean(0).astype(int); lo = b.min(0) - 25; hi = b.max(0) + 25
fig, axs = plt.subplots(2, 5, figsize=(22, 9))
for r, sl in enumerate([(slice(lo[0], hi[0]), slice(lo[1], hi[1]), c[2] - 10), (slice(lo[0], hi[0]), c[1], slice(lo[2], hi[2]))]):
    for j, (n, L) in enumerate([('NextBrain', G)] + list(preds.items())):
        axs[r, j].imshow(I[sl].T, origin='lower', cmap='gray')
        axs[r, j].imshow(np.ma.masked_equal(L[sl], 0).T, origin='lower', cmap='tab20', vmin=0, vmax=19, alpha=0.5, interpolation='nearest')
        axs[r, j].contour(np.isin(L[sl], BS).T, [0.5], colors='r', linewidths=1); axs[r, j].set_title(n); axs[r, j].axis('off')
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Mechanism: what touches the background in the templates

The templates (and so all 1000 training images) are single hemispheres with a half brainstem. Label maps
of 3 templates, axial and coronal through the brainstem (cyan = CSF 18, yellow-green = ventricles 17):
""")

code(r"""
fig, axs = plt.subplots(3, 4, figsize=(20, 15))
for r, c in enumerate([1, 3, 5]):
    A = np.asarray(nib.load(OUTS / f'nxb16/labels/case-{c}.nii.gz').dataobj); B = np.asarray(nib.load(OUTS / f'nxb18/labels/case-{c}.nii.gz').dataobj)
    b = np.argwhere(np.isin(A, BS)); z = int(np.percentile(b[:, 2], 40)); y = int(np.median(b[:, 1]))
    for k, (L, n) in enumerate([(A, 'nxb16'), (B, 'nxb18')]):
        axs[r, 2 * k].imshow(L[:, :, z].T, origin='lower', cmap='tab20', vmin=0, vmax=19, interpolation='nearest'); axs[r, 2 * k].set_title(f'case-{c} {n} axial')
        axs[r, 2 * k + 1].imshow(L[:, y, :].T, origin='lower', cmap='tab20', vmin=0, vmax=19, interpolation='nearest'); axs[r, 2 * k + 1].set_title(f'case-{c} {n} coronal')
for a in axs.flat: a.axis('off')
plt.tight_layout(); plt.show()
""")

md(r"""
Count the tissue voxels (labels 1–16) that touch the background directly (0.4 mm grid), and which way the
brainstem's background faces point. "medial" = the side of the brain bounding box closest to the brainstem.
""")

code(r"""
def contact(c):
    out = []
    for net in ('nxb16', 'nxb18'):
        L = np.asarray(nib.load(OUTS / f'{net}/labels/case-{c}.nii.gz').dataobj)[::2, ::2, ::2]
        bg = L == 0; tissue = (L > 0) & (L < 17)
        cont = tissue & ndi.binary_dilation(bg)
        bsm = np.isin(L, BS)
        br = np.argwhere(L > 0); bsx = np.median(np.argwhere(bsm)[:, 0])
        medial_is_low = abs(bsx - br[:, 0].min()) < abs(bsx - br[:, 0].max())
        faces = {d: int((bsm & np.roll(bg, s, axis=0)).sum()) for d, s in (('x-', 1), ('x+', -1))}
        med, lat = (faces['x-'], faces['x+']) if medial_is_low else (faces['x+'], faces['x-'])
        out.append({'case': f'case-{c}', 'net': net, 'tissue-bg contact voxels': int(cont.sum()),
                    'share of contact that is brainstem': (cont & bsm).sum() / cont.sum(),
                    'share WM': (cont & (L == 1)).sum() / cont.sum(),
                    'share thalamus+hypothal.': (cont & np.isin(L, [7, 8, 13, 14])).sum() / cont.sum(),
                    'brainstem bg faces medial': med, 'brainstem bg faces lateral': lat})
    return out
f = RES / 'template-contact.csv'
if not f.exists():
    with ProcessPoolExecutor(5) as ex: pd.DataFrame([r for o in ex.map(contact, range(1, 6)) for r in o]).to_csv(f, index=False)
display(pd.read_csv(f).round(2))
""")

md(r"""
* **nxb16:** ~0.5–0.8 M tissue voxels touch the background (the whole brain surface); the brainstem is a few %.
  The cut face looks like any other brain/background edge.
* **nxb18:** the CSF rim (`background ↔ csf` dilation, prob 0.8, 1–4 iterations) covers the brain surface, so only
  ~35 k voxels still touch the background, and **~40 % of them are brainstem**. The rest is mainly WM, thalamus and
  hypothalamus at the same cut plane (corpus callosum, diencephalon).
* The brainstem keeps ~80–90 % of its background contact (≈15 k vs ≈19 k voxels in nxb16): the CSF added by
  `add_csf_to_labels` barely covers it. Its bare faces point about 2:1 medially (the cut face), but the lateral
  faces are also bare. So in nxb18 **the brainstem is "the tissue that touches background"**, while all the
  other structures are wrapped in CSF. In real images the brainstem is surrounded by CSF cisterns and, at the
  midline, by its own other half.

So nxb18 gets a strong, consistent training signal that **the brainstem ends at a flat medial face**. That
face never exists in a whole brain. With mirroring, the net expects a half brainstem on each side. When the
intensity is weak (P site), it closes each half before the midline and fills the midline strip with WM / GM /
cerebellum labels. nxb16 had the same hemisphere data, but without the CSF rim the cut face was not a
distinctive pattern, so its prior was weaker (it still shows the gap on some cases, section 5).

## 7. Side findings

1. **Morphology pair not converted.** `fixed_tree_training_csf/generate_data/config.json` still has
   `["background", "pons_l3", {"n_iter": randint[1,3], "prob": 0.3}]`. In nxb18 the outer pons surface touches CSF, not
   background, so this pair now only erodes or dilates the pons **at the medial cut face** (the only place where pons
   touches background). It does nothing for the outer pons border and it adds variation to exactly the artificial
   face described above. It was probably meant to become `["csf", "pons_l3", ...]`, like the other pairs.
2. **The nxb18 MRIxFields prediction job crashed** (`predictions/mrixfields/logs/gpu*_part*.log`, ~19:47): SimpleITK
   could not find `fixed_tree_training_csf/data_shared/test/.../FLAIR/7T/sub-R0772_ses-7T_FLAIR_0000.nii.gz`. That fits
   the `data_shared/test` symlink being removed while the job was running (see `changed.txt`). Done: FLAIR 3T 163/163,
   FLAIR 7T 46/104; T1w / T2w not predicted, and nothing has been mapped to the final `<contrast>/<field>` folders.
   Running `predict.sh` again resumes it (`--continue_prediction`).
3. The evaluation in this notebook only covers FLAIR 3T, because the other contrasts are not predicted yet.

## 8. What to do

**Without retraining (quick check / workaround):** predict each hemisphere separately (other half set to 0) and
stitch the two at the midline. Tested on 6 cases: nxb18 brainstem Dice 0.75–0.83. Here the midline came from the
reference brainstem. In practice it must come from the image: a symmetry-plane fit, a registration to MNI, or the
hemisphere labels of SynthSeg / SuperSynth. This doubles the inference time.

**Proper fix, in the training data** (also helps nxb16, which has a smaller version of the same gap):
1. Train on **whole brains**: mirror each hemisphere template across its cut plane (or join two templates) so that
   the brainstem and the diencephalon are continuous at the midline. This removes the artificial face completely.
2. If you keep hemispheres: make the cut face unremarkable. Put random content beyond it (e.g. a mirrored, flipped or
   shifted copy of the image, or random tissue labels marked "ignore") instead of clean background, and/or let the CSF
   rim also cover the cut plane, so "tissue touches background" is no longer specific to the midline.
3. Check `other_codes/add_csf_to_labels`: it leaves most of the brainstem surface without CSF (section 6). Real
   brainstems sit in CSF cisterns (prepontine, ambient, cisterna magna); a CSF layer around the brainstem would make
   it like the other structures.
4. Change the `background ↔ pons_l3` pair to `csf ↔ pons_l3` (section 7.1).

After any of these, a quick check is the `orig` vs `hemi_merged` comparison in `experiments/`: if the network has
lost the half-brainstem prior, both should give the same Dice.
""")

nb.cells = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, HERE / 'brainstem-problem_findings.ipynb')
print('written', HERE / 'brainstem-problem_findings.ipynb')
