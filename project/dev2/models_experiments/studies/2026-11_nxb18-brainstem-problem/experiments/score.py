"""Brainstem (labels 11+12) Dice / recall of the experiment predictions -> scores.csv.
For hemiL / hemiR only the kept side is scored (reference cut at the same midline).
hemi_merged = hemiL prediction for x <= midline + hemiR prediction for x > midline (full brain)."""
# Paths adapted to models_experiments/ by the reorganization of 2026-11-26.
from pathlib import Path
import numpy as np, nibabel as nib, pandas as pd
ME = Path(__file__).resolve().parents[3]          # models_experiments
GT = ME / 'data/real/mrixfields/gt/nextbrain/nxb16/FLAIR/3T'          # NextBrain -> nxb16 labels
HERE = Path(__file__).resolve().parent
rows = []
jobs = [(f.parent.parent.name, f.parent.name, f.name[:-7]) for f in sorted((HERE / 'preds').glob('*/*/*.nii.gz'))]
jobs += [(n, 'hemi_merged', c) for n, k, c in jobs if k == 'orig']
for net, cond, case in jobs:
    g = np.asarray(nib.load(GT / f'{case}_0000.nii.gz').dataobj)
    gb = np.isin(g, [11, 12])
    mid = int(np.median(np.argwhere(gb)[:, 0])); x = np.arange(g.shape[0])[:, None, None]
    if cond == 'hemi_merged':
        pl = np.asarray(nib.load(HERE / 'preds' / net / 'hemiL' / f'{case}.nii.gz').dataobj)
        pr = np.asarray(nib.load(HERE / 'preds' / net / 'hemiR' / f'{case}.nii.gz').dataobj)
        p = np.where(x <= mid, pl, pr)
    else:
        p = np.asarray(nib.load(HERE / 'preds' / net / cond / f'{case}.nii.gz').dataobj)
    pb = np.isin(p, [11, 12])
    keep = {'hemiL': x <= mid, 'hemiR': x >= mid}.get(cond, np.ones_like(x, bool))
    keep = np.broadcast_to(keep, g.shape)
    gb, pb = gb & keep, pb & keep
    midband = np.broadcast_to(abs(x - mid) <= 4, g.shape)
    rows.append(dict(net=net, cond=cond, case=case, dice=2 * (gb & pb).sum() / (gb.sum() + pb.sum()),
                     vol_ratio=pb.sum() / gb.sum(), recall_midline=(pb & gb & midband).sum() / max((gb & midband).sum(), 1)))
df = pd.DataFrame(rows); df.to_csv(HERE / 'scores.csv', index=False)
print(df.pivot_table(index=['case'], columns=['cond', 'net'], values='dice').round(2).to_string())
print(df.pivot_table(index=['case'], columns=['cond', 'net'], values='recall_midline').round(2).to_string())
