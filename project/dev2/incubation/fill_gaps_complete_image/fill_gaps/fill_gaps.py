#!/usr/bin/env python
"""
fill_gaps.py -- close the background gaps left inside a whole-brain NextBrain label map.

Three masks of BACKGROUND voxels are computed on the input labels; the voxels of their union take
the label of the nearest tissue voxel (non-background, not in the union).

  M1  enclosed holes  background components NOT connected to the outer background and NOT touching
                      the cortex (GM, cerebellar GM): cavities inside WM / deep GM (and the other
                      non-cortical tissue: brainstem, CSF). Cavities touching the cortex are only
                      filled where M2 / M3 cover them.
  M2  GM-WM gaps      background voxels (outer or enclosed) in a NARROW gap between cortex (GM,
                      cerebellar GM) AND white matter (WM, cerebellar WM). A voxel is a gap voxel when
                        - it is added by a morphological closing of the brain mask (ball of radius
                          gap_mm): only concavities narrower than ~2 * gap_mm are closed, so the
                          outer surface and wide spaces (cisterns, fissures) are never touched, and
                        - it is within gap_mm of white matter AND within gap_mm of cortex.
                      Sulci are kept open: a sulcus is bordered by cortex on both sides and its
                      fundus is about one cortical thickness (~2-3 mm) away from the WM, so with the
                      default gap_mm (0.6 mm) it does not satisfy the WM condition.
  M3  brainstem gaps  the whole brain was built by mirroring hemispheres, which left holes in the
                      brainstem around the mid-plane. The brainstem mask (all "Brainstem" labels) is
                      closed with a ball of radius bs_mm; the background voxels added by the closing
                      are the gaps.

Filling M2 / M3 can close off new background pockets: M1 is computed once more on the output and
those pockets are filled too (they are added to M1 in the fill mask).

Label sets come from a seg7-style mapping yaml (groups "Gray Matter", "Cerebellum Gray Matter",
"White Matter", "Cerebellum White Matter", "Brainstem").

Speed
-----
All the distance computations are thresholded at a small radius, so they are done in slabs along
axis 0 with a halo (exact for the threshold) and run in threads (scipy's EDT releases the GIL).
Enclosed holes come from one connected-component labelling of the background instead of
binary_fill_holes (an iterative dilation, the main cost of the previous version). The nearest
label fill is also done in slabs: a voxel whose nearest source is farther than the halo is
recomputed on a full crop, so the result is exact.

Command line (one file)
------------
    conda run -n nxb python fill_gaps.py -i in.nii.gz -o out.nii.gz --mapping mapping_seg7.yaml
    conda run -n nxb python fill_gaps.py -i in.nii.gz -o out.nii.gz --mapping mapping_seg7.yaml \\
        --mask-out fill_mask.nii.gz --stats-out stats.json --gap-mm 0.8 --bs-mm 1.0

    outputs  -o            filled labels (same grid, affine and dtype as the input)
             --mask-out    uint8 bit mask of the filled voxels: 1 = M1 hole, 2 = M2 GM-WM gap,
                           4 = M3 brainstem gap (a voxel in several masks has the sum)
             --stats-out   statistics json (voxel / component counts, timings per stage)

Library
-------
    from fill_gaps import fill_gaps, label_classes, run
    cls = label_classes("mapping_seg7.yaml")              # {"gm": ..., "wm": ..., "bs": ...}
    out, fill, info = fill_gaps(labels, zooms, cls["gm"], cls["wm"], cls["bs"])
    stats = run("in.nii.gz", "out.nii.gz", "mapping_seg7.yaml", mask_path=..., stats_path=...)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

DEV2 = Path(__file__).resolve().parents[3]                   # .../project/dev2
sys.path.insert(0, str(DEV2 / "libraries/nxb_mappings"))
from nxb_label_mapping import load_groups  # noqa: E402

GAP_MM = 0.6                 # M2: closing radius and max distance to GM / WM for a gap voxel
BS_MM = 1.0                  # M3: closing radius of the brainstem mask
HALO_MM = 5.0                # nearest fill: slab halo; farther voxels are recomputed on a full crop
WORKERS = min(16, os.cpu_count() or 1)
M1, M2, M3 = 1, 2, 4         # bits in the fill mask
GM_GROUPS = ("Gray Matter", "Cerebellum Gray Matter")
WM_GROUPS = ("White Matter", "Cerebellum White Matter")
BS_GROUPS = ("Brainstem",)


def label_classes(mapping, gm_groups=GM_GROUPS, wm_groups=WM_GROUPS, bs_groups=BS_GROUPS):
    """{"gm": cortex labels, "wm": white-matter labels, "bs": brainstem labels} from a mapping yaml."""
    g = load_groups(mapping)
    return {k: np.array(sorted({l for n in groups for l in g[n]}))
            for k, groups in (("gm", gm_groups), ("wm", wm_groups), ("bs", bs_groups))}


# =============================================================================
# helpers
# =============================================================================
def bbox(mask, margin, shape):
    """Slices of the bounding box of `mask`, enlarged by `margin` voxels (int or per axis)."""
    margin = np.broadcast_to(margin, (mask.ndim,))
    sl = []
    for ax in range(mask.ndim):
        idx = np.nonzero(mask.any(tuple(a for a in range(mask.ndim) if a != ax)))[0]
        sl.append(slice(max(int(idx[0]) - int(margin[ax]), 0), min(int(idx[-1]) + int(margin[ax]) + 1, shape[ax])))
    return tuple(sl)


def lut_isin(labels, values):
    """np.isin(labels, values) for integer labels, through a lookup table (much faster)."""
    lut = np.zeros(max(int(labels.max()), int(np.max(values, initial=0))) + 1, bool)
    lut[np.asarray(values, int)] = True
    return lut[labels]


def _slabs(n, halo, workers):
    """(core_lo, core_hi, lo, hi) slabs covering range(n) along axis 0, `halo` extra slices each side."""
    k = max(1, min(4 * workers, n // max(4 * halo, 8)))
    edges = np.linspace(0, n, k + 1).astype(int)
    return [(a, b, max(a - halo, 0), min(b + halo, n)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def dilate(mask, r_mm, zooms, workers=WORKERS):
    """Voxels within r_mm (Euclidean, in mm) of `mask` -- EDT in threaded slabs, exact."""
    out = np.zeros_like(mask, dtype=bool)
    h = int(np.ceil(r_mm / zooms[0])) + 1

    def work(s):
        a, b, lo, hi = s
        sub = mask[lo:hi]
        if sub.any():
            d = ndi.distance_transform_edt(~sub, sampling=zooms)
            out[a:b] = d[a - lo:b - lo] <= r_mm
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, _slabs(mask.shape[0], h, workers)))
    return out


def closing(mask, r_mm, zooms, workers=WORKERS):
    """Closing of `mask` with a ball of radius r_mm (outside the array = background)."""
    p = [int(np.ceil(r_mm / z)) + 2 for z in zooms]
    m = np.pad(mask, [(q, q) for q in p])
    c = ~dilate(~dilate(m, r_mm, zooms, workers), r_mm, zooms, workers)
    return c[tuple(slice(q, -q) for q in p)]


def nearest_fill(labels, targets, zooms, workers=WORKERS, halo_mm=HALO_MM):
    """Copy of `labels` where the `targets` voxels take the label of the nearest source voxel
    (non-background and not a target). Exact: slabs with a halo of halo_mm, and the voxels whose
    nearest source is farther than halo_mm are recomputed on the whole crop."""
    out = labels.copy()
    if not targets.any():
        return out
    hv = [int(np.ceil(halo_mm / z)) + 1 for z in zooms]
    sl = bbox(targets, hv, labels.shape)
    lab, tgt, o = labels[sl], targets[sl], out[sl]                 # views
    far = np.zeros_like(tgt)

    def fill(a, b, lo, hi):
        t = tgt[lo:hi]
        if not t[a - lo:b - lo].any():
            return
        sub = lab[lo:hi]
        src = (sub > 0) & ~t
        core = np.zeros_like(t)
        core[a - lo:b - lo] = t[a - lo:b - lo]
        if not src.any():
            far[lo:hi] |= core
            return
        d, idx = ndi.distance_transform_edt(~src, sampling=zooms, return_indices=True)
        o[lo:hi][core] = sub[tuple(i[core] for i in idx)]
        far[lo:hi] |= core & (d > halo_mm)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda s: fill(*s), _slabs(tgt.shape[0], hv[0], workers)))
    if far.any():                                                   # rare: big cavities
        src = (lab > 0) & ~tgt
        idx = ndi.distance_transform_edt(~src, sampling=zooms, return_distances=False, return_indices=True)
        o[far] = lab[tuple(i[far] for i in idx)]
    return out


# =============================================================================
# masks
# =============================================================================
def enclosed_holes(labels, gm):
    """(holes not touching cortex, holes touching cortex): background components (6-connectivity)
    not connected to the volume border. `gm` is the boolean cortex mask."""
    bg = labels == 0
    comp, n = ndi.label(bg)
    keep = np.ones(n + 1, bool)
    keep[0] = False
    for ax in range(3):                                             # outer background
        for i in (0, -1):
            keep[np.take(comp, i, axis=ax)] = False
    enclosed = keep[comp]
    # components with a cortex voxel among their 6 neighbours
    adj = np.zeros_like(gm)
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        adj[tuple(a)] |= gm[tuple(b)]
        adj[tuple(b)] |= gm[tuple(a)]
    touch = np.zeros(n + 1, bool)
    touch[comp[enclosed & adj]] = True
    inner = enclosed & ~touch[comp]
    return inner, enclosed & ~inner


def gm_wm_gaps(labels, zooms, gm, wm, gap_mm, workers=WORKERS):
    """M2: background voxels in a narrow (< ~2*gap_mm) gap between cortex and white matter."""
    bg = labels == 0
    cand = bg & dilate(wm, gap_mm, zooms, workers) & dilate(gm, gap_mm, zooms, workers)
    if not cand.any():
        return cand
    # the closing only matters at the candidates: crop (the crop border is background, as outside)
    sl = bbox(cand, [int(np.ceil(3 * gap_mm / z)) + 3 for z in zooms], labels.shape)
    out = np.zeros_like(cand)
    out[sl] = cand[sl] & closing(~bg[sl], gap_mm, zooms, workers)
    return out


def brainstem_gaps(labels, zooms, bs, bs_mm, workers=WORKERS):
    """M3: background voxels added by a closing (radius bs_mm) of the brainstem mask."""
    out = np.zeros_like(bs)
    if not bs.any():
        return out
    sl = bbox(bs, 0, labels.shape)
    out[sl] = closing(bs[sl], bs_mm, zooms, workers) & (labels[sl] == 0)
    return out


# =============================================================================
# main algorithm
# =============================================================================
def fill_gaps(labels, zooms, gm_labels, wm_labels, bs_labels, gap_mm=GAP_MM, bs_mm=BS_MM, workers=WORKERS):
    """Fill M1 (enclosed holes), M2 (GM-WM gaps) and M3 (brainstem gaps) with the nearest label.

    Returns (filled labels, uint8 bit mask 1/2/4 = M1/M2/M3, info dict with timings and the
    enclosed holes left in the output).
    """
    zooms = tuple(float(z) for z in zooms)
    t, tm = time.time(), {}

    def tick(k):
        nonlocal t
        tm[k] = round(time.time() - t, 1)
        t = time.time()

    gm, wm, bs = lut_isin(labels, gm_labels), lut_isin(labels, wm_labels), lut_isin(labels, bs_labels)
    tick("classes")
    m1, _ = enclosed_holes(labels, gm)
    tick("m1_holes")
    m2 = gm_wm_gaps(labels, zooms, gm, wm, gap_mm, workers)
    tick("m2_gm_wm_gaps")
    m3 = brainstem_gaps(labels, zooms, bs, bs_mm, workers)
    tick("m3_brainstem_gaps")

    fill = m1.astype(np.uint8) * M1 | m2.astype(np.uint8) * M2 | m3.astype(np.uint8) * M3
    out = nearest_fill(labels, fill > 0, zooms, workers)
    tick("nearest_fill")
    # filling M2 / M3 can close off new background pockets: M1 again on the output (added to M1)
    inner, cortical = enclosed_holes(out, lut_isin(out, gm_labels))
    pockets = int(inner.sum())
    if pockets:
        out = nearest_fill(out, inner, zooms, workers)
        fill[inner] |= M1
        inner, cortical = enclosed_holes(out, lut_isin(out, gm_labels))
    tick("m1_new_pockets")
    info = {"m1_new_pockets_vox": pockets, "remaining_holes_vox": int(inner.sum()),
            "kept_cortical_holes_vox": int(cortical.sum()), "sec_stage": tm}
    return out, fill, info


def fill_stats(fill):
    """Voxel / component counts of each mask and of their union."""
    s = {}
    for k, bit in (("m1", M1), ("m2", M2), ("m3", M3)):
        m = (fill & bit) > 0
        s[f"{k}_vox"], s[f"{k}_comp"] = int(m.sum()), int(ndi.label(m)[1])
    s["union_vox"] = int((fill > 0).sum())
    return s


# =============================================================================
# file I/O
# =============================================================================
def save_like(arr, ref_img, path):
    img = nib.Nifti1Image(arr, ref_img.affine, ref_img.header)
    img.set_data_dtype(arr.dtype)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def run(in_path, out_path, mapping, mask_path=None, stats_path=None, gap_mm=GAP_MM, bs_mm=BS_MM,
        workers=WORKERS):
    """Fill one label file. Optional fill mask and stats json. Returns the stats dict."""
    t0 = time.time()
    img = nib.load(str(in_path))
    labels = np.asarray(img.dataobj)
    zooms = img.header.get_zooms()[:3]
    cls = label_classes(mapping)
    t_load = round(time.time() - t0, 1)

    out, fill, info = fill_gaps(labels, zooms, cls["gm"], cls["wm"], cls["bs"], gap_mm, bs_mm, workers)
    t1 = time.time()
    stats = {"input": str(in_path), "output": str(out_path), "gap_mm": gap_mm, "bs_mm": bs_mm,
             **fill_stats(fill), **info}
    stats["sec_stage"] = {"load": t_load, **info["sec_stage"], "stats": round(time.time() - t1, 1)}

    t1 = time.time()
    save_like(out.astype(labels.dtype), img, out_path)
    if mask_path is not None:
        save_like(fill, img, mask_path)
    stats["sec_stage"]["save"] = round(time.time() - t1, 1)
    stats["sec"] = round(time.time() - t0, 1)
    if stats_path is not None:
        Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
        Path(stats_path).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="input label map (.nii / .nii.gz)")
    ap.add_argument("-o", "--output", required=True, help="output filled label map")
    ap.add_argument("--mapping", required=True, help="seg7-style mapping yaml (GM / WM / Brainstem groups)")
    ap.add_argument("--mask-out", help="output uint8 bit mask (1 = M1 hole, 2 = M2 GM-WM gap, 4 = M3 brainstem gap)")
    ap.add_argument("--stats-out", help="output statistics json")
    ap.add_argument("--gap-mm", type=float, default=GAP_MM, help=f"M2 radius (default {GAP_MM} mm)")
    ap.add_argument("--bs-mm", type=float, default=BS_MM, help=f"M3 brainstem closing radius (default {BS_MM} mm)")
    ap.add_argument("--workers", type=int, default=WORKERS, help=f"threads (default {WORKERS})")
    a = ap.parse_args()
    run(a.input, a.output, a.mapping, a.mask_out, a.stats_out, a.gap_mm, a.bs_mm, a.workers)


if __name__ == "__main__":
    main()
