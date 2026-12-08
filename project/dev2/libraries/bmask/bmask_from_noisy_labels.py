"""
bmask_from_noisy_labels: brain mask from a label map, removing "noise" labels.

Problem
-------
Automatic segmentations often contain small spurious blobs (isolated voxels,
small islands, or thin "bridges" of labels) outside the brain. They are not
part of the anatomy, they come from segmentation errors.

Strategy (binary morphology on the foreground of the segmentation)
------------------------------------------------------------------
    1. Foreground       : every voxel with label > 0.
    2. Opening          : erosion followed by dilation with a ball of radius
                          `open_radius_mm`. It removes structures thinner than
                          the ball and, importantly, cuts thin bridges that
                          connect noise blobs to the brain.
    3. Largest component: label the connected components of the opened mask
                          and keep the largest one (the brain). Optionally keep
                          other components larger than `min_comp_ratio` x the
                          largest (useful if the brain is split, e.g. hemis).
    4. Recover details  : the opening also erodes thin real anatomy (gyri
                          tips, borders). We dilate the kept component by
                          the same radius (+1 voxel) and intersect it with the
                          original foreground: the original boundary is
                          restored near the brain, while far noise stays out.
    5. Clean residues   : step 4 may re-introduce tiny fragments that only
                          touch the dilated region. Run a last connected
                          component analysis and keep the largest one again.
    6. Protect labels   : steps 2-5 work on the binary foreground and do not
                          know about structures, so a small structure that is
                          detached from the brain (e.g. optic nerve, pineal
                          body) can be removed completely. For every label we
                          measure the fraction of its volume removed; if it is
                          more than `max_tissue_loss` (default 0.2 = 20 %) the
                          removal is undone for that label: ALL its voxels are
                          copied back from the original segmentation.
    7. Brain mask       : morphological closing (dilation + erosion) of the
                          final foreground (step 6) to smooth the surface and
                          seal small gaps, then fill interior (fully enclosed)
                          3D holes. Optionally (`fill_2d`) also fill holes
                          slice by slice along each axis, which closes
                          cavities open on one side but can also fill deep
                          sulci.
    8. Clean labels     : original labels kept only inside the final
                          foreground of step 6 (labels are NEVER changed, only
                          set to 0 if they are noise). The holes filled in the
                          brain mask stay label 0 in the label map.

Speed (device)
--------------
The dilations / erosions (steps 2, 4 and 7) are the slow part: scipy runs
them on a single CPU core (the 1 mm closing alone takes ~60 s on a 0.2 mm
brain). With `device="cpu"` (default) or `device="cuda"` they are computed
with PyTorch as a 3D convolution with the same ball:
    dilation(x) = conv(x, ball) > 0            (any voxel of the ball is set)
    erosion(x)  = conv(x, ball) == ball.sum()  (all voxels of the ball set)
with zero padding (= scipy's border_value=0). The result is IDENTICAL to scipy
(verified voxel by voxel on all cases), only faster: multi-threaded on CPU,
or on GPU. `device="scipy"` uses the original scipy code (no PyTorch needed).
Connected components and hole filling always use scipy.

Python usage
------------
    from create_bmask import create_brain_mask, clean_segmentation

    bmask = create_brain_mask(seg, voxel_size=(0.2, 0.2, 0.2))       # bool
    clean_seg, bmask = clean_segmentation(seg, voxel_size=(0.2, 0.2, 0.2),
                                          device="cuda")

CLI usage (one image)
---------------------
    python create_bmask.py --i seg.nii.gz --o bmask.nii.gz
    python create_bmask.py --i seg.nii.gz --o bmask.nii.gz \\
        --o_seg seg_clean.nii.gz --open_radius_mm 0.2 --close_radius_mm 1.0 \\
        --max_tissue_loss 0.2 --device cuda
"""

import argparse
import os

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

__all__ = ["DEFAULTS", "create_brain_mask", "clean_segmentation",
           "process_file"]

# Default parameters (shared by the python API, the CLI and run_cases.py)
DEFAULTS = dict(
    open_radius_mm=0.2,    # opening ball radius (mm)
    close_radius_mm=1.0,   # closing ball radius for the brain mask (mm)
    min_comp_ratio=1.0,    # keep components >= ratio * largest (1 = largest)
    fill_2d=False,         # also fill holes slice by slice
    max_tissue_loss=0.2,   # restore a label if it loses > this fraction
    device="cpu",          # morphology backend: "cpu", "cuda[:N]" or "scipy"
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _ball(radius_mm, voxel_size):
    """Ellipsoidal structuring element of physical radius `radius_mm`.

    Using mm (and not voxels) keeps the operation consistent for any
    resolution, also for anisotropic voxels.
    """
    r_vox = [max(1, int(round(radius_mm / v))) for v in voxel_size]
    grids = np.ogrid[tuple(slice(-r, r + 1) for r in r_vox)]
    dist = sum((g / r) ** 2 for g, r in zip(grids, r_vox))
    return dist <= 1.0


def _keep_largest_components(mask, min_comp_ratio=1.0):
    """Keep the largest connected component (26-connectivity).

    Components whose size is >= `min_comp_ratio` * size_of_largest are also
    kept (min_comp_ratio=1.0 -> only the largest one).
    """
    structure = np.ones((3, 3, 3), dtype=bool)           # 26-connectivity
    lab, n = ndi.label(mask, structure=structure)
    if n == 0:
        return mask.copy(), 0, 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0                                         # ignore background
    keep_ids = np.flatnonzero(sizes >= min_comp_ratio * sizes.max())
    return np.isin(lab, keep_ids), n, len(keep_ids)


def _fill_holes(mask, fill_2d=False):
    """Fill enclosed holes in 3D (and optionally slice by slice on 3 axes)."""
    out = ndi.binary_fill_holes(mask)
    if not fill_2d:
        return out
    for axis in range(3):
        out = np.moveaxis(out, axis, 0)
        for i in range(out.shape[0]):
            out[i] = ndi.binary_fill_holes(out[i])
        out = np.moveaxis(out, 0, axis)
    return out


def _crop_to_bbox(mask, margin):
    """Bounding box (with margin) of `mask`, to speed up morphology.

    Computed from the projections of the mask on each axis (much faster
    than listing the coordinates of every foreground voxel).
    """
    bbox = []
    for axis in range(mask.ndim):
        other = tuple(a for a in range(mask.ndim) if a != axis)
        nz = np.flatnonzero(mask.any(axis=other))
        lo = max(nz[0] - margin, 0)
        hi = min(nz[-1] + margin + 1, mask.shape[axis])
        bbox.append(slice(int(lo), int(hi)))
    return tuple(bbox)


# --------------------------------------------------------------------------- #
# Morphology backend: scipy (1 core) or PyTorch convolution (CPU threads / GPU)
# --------------------------------------------------------------------------- #
class _Morph:
    """Binary dilation / erosion with an arbitrary (symmetric) structuring
    element, either with scipy or with a PyTorch 3D convolution.

    PyTorch version: counts = conv3d(mask, se) with zero padding, then
        dilation = counts > 0          erosion = counts == se.sum()
    Inputs are 0/1 so the float32 sums are exact integers. Zero padding
    reproduces scipy's border_value=0 (outside of the volume = background).
    The structuring elements used here are symmetric, so the correlation
    computed by conv3d equals the morphological operation.
    """

    def __init__(self, device="cpu"):
        self.device = device
        if device == "scipy":
            self.torch = None
            return
        try:
            import torch
        except ImportError as e:
            raise ImportError(f"device='{device}' needs PyTorch; install it "
                              f"or use device='scipy'") from e
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' but no GPU is available")
        self.torch = torch
        self.F = torch.nn.functional

    # ---- scipy ------------------------------------------------------------ #
    def _scipy(self, op, mask, se):
        f = ndi.binary_dilation if op == "dilate" else ndi.binary_erosion
        return f(mask, structure=se)

    # ---- torch ------------------------------------------------------------ #
    def _to_t(self, mask):
        return self.torch.from_numpy(np.ascontiguousarray(mask)).to(
            self.device, dtype=self.torch.float32)[None, None]

    def _t_op(self, op, x, se):
        """x: (1,1,D,H,W) float 0/1 tensor -> same shape, 0/1."""
        k = self.torch.from_numpy(se.astype(np.float32)).to(self.device)
        pad = [s // 2 for s in se.shape]
        counts = self.F.conv3d(x, k[None, None], padding=pad)
        if op == "dilate":
            out = counts > 0.5
        else:
            out = counts > float(se.sum()) - 0.5
        del counts
        return out.to(self.torch.float32)

    def _run(self, ops, mask):
        """Apply a sequence of (op, se) to a bool numpy mask."""
        if self.torch is None:
            for op, se in ops:
                mask = self._scipy(op, mask, se)
            return mask
        with self.torch.no_grad():
            x = self._to_t(mask)
            for op, se in ops:
                x = self._t_op(op, x, se)
            out = x[0, 0].bool().cpu().numpy()
        del x
        return out

    # ---- public ----------------------------------------------------------- #
    def dilation(self, mask, se):
        return self._run([("dilate", se)], mask)

    def opening(self, mask, se):        # erosion then dilation
        return self._run([("erode", se), ("dilate", se)], mask)

    def closing(self, mask, se):        # dilation then erosion
        return self._run([("dilate", se), ("erode", se)], mask)


def _protect_labels(seg, clean_fg, max_tissue_loss):
    """Step 6: restore every label that lost more than `max_tissue_loss`
    (fraction, 0-1) of its volume. Returns the new foreground and a list of
    (label, lost fraction) restored.
    """
    removed = (seg > 0) & ~clean_fg
    if not removed.any():
        return clean_fg, []
    n_lab = int(seg.max()) + 1
    n_total = np.bincount(seg.ravel(), minlength=n_lab)          # voxels/label
    n_removed = np.bincount(seg[removed], minlength=n_lab)       # removed/label
    lost = n_removed / np.maximum(n_total, 1)
    lost[0] = 0.0                                                # background
    to_restore = np.flatnonzero(lost > max_tissue_loss)
    if len(to_restore) == 0:
        return clean_fg, []
    # copy the whole structure back from the original segmentation
    clean_fg = clean_fg | np.isin(seg, to_restore)
    return clean_fg, [(int(l), float(lost[l])) for l in to_restore]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def clean_segmentation(seg, voxel_size=(1.0, 1.0, 1.0),
                       open_radius_mm=DEFAULTS["open_radius_mm"],
                       close_radius_mm=DEFAULTS["close_radius_mm"],
                       min_comp_ratio=DEFAULTS["min_comp_ratio"],
                       fill_2d=DEFAULTS["fill_2d"],
                       max_tissue_loss=DEFAULTS["max_tissue_loss"],
                       device=DEFAULTS["device"],
                       verbose=False):
    """Remove noise from a segmentation and compute its brain mask.

    Parameters
    ----------
    seg : np.ndarray (3D, integer)
        Label map, 0 = background.
    voxel_size : tuple of 3 floats
        Voxel size in mm (e.g. ``img.header.get_zooms()[:3]``).
    open_radius_mm : float
        Radius of the opening ball (step 2). Bridges thinner than ~2x this
        value are cut. Keep it small: 0.6 mm at 0.2 mm resolution also removed
        real thin anatomy (optic nerve / chiasm, pineal body, cortex tips).
    close_radius_mm : float
        Radius of the closing ball for the brain mask (step 7).
    min_comp_ratio : float
        Keep components >= ratio * largest (1.0 = largest only).
    fill_2d : bool
        Also fill holes slice by slice (may fill deep sulci).
    max_tissue_loss : float in [0, 1]
        If a label loses more than this fraction of its volume, the whole
        label is copied back from `seg` (1.0 = never restore).
    device : str
        Backend for dilations / erosions: "cpu" (PyTorch, multi-threaded,
        default), "cuda" / "cuda:N" (PyTorch on GPU) or "scipy" (single
        core, no PyTorch needed). All give identical results.
    verbose : bool
        Print what is done at each step.

    Returns
    -------
    clean_seg : np.ndarray, same dtype as `seg`
        `seg` with the noise voxels set to 0.
    bmask : np.ndarray (bool)
        Brain mask.
    """
    log = print if verbose else (lambda *a, **k: None)
    seg = np.asarray(seg)
    if seg.ndim != 3:
        raise ValueError(f"seg must be 3D, got shape {seg.shape}")
    if not 0.0 <= max_tissue_loss <= 1.0:
        raise ValueError("max_tissue_loss must be a fraction in [0, 1]")

    # 1. Foreground ----------------------------------------------------------
    fg_full = seg > 0
    if not fg_full.any():
        return seg.copy(), fg_full

    # Work on a crop around the foreground: morphology on a 0.2 mm volume is
    # expensive, and the background far from the labels is irrelevant.
    margin = int(np.ceil(max(open_radius_mm, close_radius_mm)
                         / min(voxel_size))) + 3
    bbox = _crop_to_bbox(fg_full, margin)
    fg = fg_full[bbox]

    se_open = _ball(open_radius_mm, voxel_size)
    se_close = _ball(close_radius_mm, voxel_size)
    morph = _Morph(device)

    # 2. Opening: remove thin structures / cut bridges to noise --------------
    opened = morph.opening(fg, se_open)

    # 3. Keep the largest component(s) = the brain ---------------------------
    core, n_comp, n_kept = _keep_largest_components(opened, min_comp_ratio)
    log(f"    opened mask: {n_comp} components, kept {n_kept}")

    # 4. Recover the original boundary near the brain ------------------------
    #    dilate the core by the opening radius (+1 voxel safety) and intersect
    #    with the ORIGINAL foreground.
    se_recover = ndi.binary_dilation(se_open, iterations=1)  # radius + 1 vox
    near_core = morph.dilation(core, se_recover)
    clean_fg = fg & near_core

    # 5. Last connected-component cleaning -----------------------------------
    clean_fg, n_comp, n_kept = _keep_largest_components(clean_fg,
                                                        min_comp_ratio)
    log(f"    recovered mask: {n_comp} components, kept {n_kept}")

    # 6. Protect structures: undo the removal of labels that lost too much ---
    clean_fg, restored = _protect_labels(seg[bbox], clean_fg, max_tissue_loss)
    log(f"    restored {len(restored)} labels (loss > {max_tissue_loss}): "
        + ", ".join(f"{l} ({loss:.3f})" for l, loss in restored))

    # 7. Brain mask: closing + hole filling ----------------------------------
    bmask = morph.closing(clean_fg, se_close)
    bmask = _fill_holes(bmask, fill_2d)
    bmask |= clean_fg                     # never lose a labelled voxel

    # Paste the crops back into full-size volumes
    clean_fg_full = np.zeros_like(fg_full)
    clean_fg_full[bbox] = clean_fg
    bmask_full = np.zeros_like(fg_full)
    bmask_full[bbox] = bmask

    # 8. Clean labels: zero every voxel considered noise ---------------------
    clean_seg = np.where(clean_fg_full, seg, 0).astype(seg.dtype)
    return clean_seg, bmask_full


def create_brain_mask(seg, voxel_size=(1.0, 1.0, 1.0), **params):
    """Brain mask (bool array) of a segmentation.

    Same parameters as :func:`clean_segmentation`; only the mask is returned.
    """
    return clean_segmentation(seg, voxel_size, **params)[1]


def process_file(input_path, output_mask_path, output_seg_path=None,
                 verbose=False, **params):
    """Read a NIfTI segmentation, save its brain mask (uint8) and optionally
    the cleaned segmentation. Header / affine are copied from the input.

    Returns (clean_seg, bmask) as numpy arrays.
    """
    img = nib.load(input_path)
    seg = np.asanyarray(img.dataobj)
    voxel_size = img.header.get_zooms()[:3]
    clean_seg, bmask = clean_segmentation(seg, voxel_size, verbose=verbose,
                                          **params)
    if verbose:
        removed = int((seg > 0).sum() - (clean_seg > 0).sum())
        n_lab = int(seg.max()) + 1
        lost = np.flatnonzero((np.bincount(seg.ravel(), minlength=n_lab) > 0)
                              & (np.bincount(clean_seg.ravel(),
                                             minlength=n_lab) == 0)).tolist()
        print(f"    removed {removed} noise voxels "
              f"({removed * np.prod(voxel_size):.2f} mm3), "
              f"labels removed entirely: {lost}")

    _save(bmask.astype(np.uint8), img, output_mask_path)
    if output_seg_path is not None:
        _save(clean_seg, img, output_seg_path)
    return clean_seg, bmask


def _save(data, ref_img, path):
    """Save `data` as NIfTI with the affine / header of `ref_img`."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, ref_img.affine, hdr), path)


# --------------------------------------------------------------------------- #
# CLI (one image)
# --------------------------------------------------------------------------- #
def add_param_args(parser):
    """Add the algorithm parameters to an argparse parser (also used by
    run_cases.py)."""
    parser.add_argument("--open_radius_mm", type=float,
                        default=DEFAULTS["open_radius_mm"],
                        help="radius of the opening ball (mm). Bridges thinner "
                             "than ~2x this value are cut. Default: %(default)s")
    parser.add_argument("--close_radius_mm", type=float,
                        default=DEFAULTS["close_radius_mm"],
                        help="radius of the closing ball for the brain mask "
                             "(mm). Default: %(default)s")
    parser.add_argument("--min_comp_ratio", type=float,
                        default=DEFAULTS["min_comp_ratio"],
                        help="keep components >= ratio * largest "
                             "(1.0 = largest only). Default: %(default)s")
    parser.add_argument("--fill_2d", action="store_true",
                        help="also fill holes slice by slice (may fill deep "
                             "sulci)")
    parser.add_argument("--max_tissue_loss", type=float,
                        default=DEFAULTS["max_tissue_loss"],
                        help="fraction in [0, 1]: if a label loses more than "
                             "this fraction of its volume, the whole label is "
                             "copied back from the input (1.0 = never "
                             "restore). Default: %(default)s")
    parser.add_argument("--device", default=DEFAULTS["device"],
                        help="backend for dilations / erosions: 'cpu' "
                             "(PyTorch, multi-threaded), 'cuda' / 'cuda:N' "
                             "(GPU) or 'scipy' (1 core, no PyTorch). Same "
                             "result, different speed. Default: %(default)s")
    return parser


def params_from_args(args):
    """Algorithm parameters (dict) from parsed argparse arguments."""
    return {k: getattr(args, k) for k in DEFAULTS}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--i", required=True, help="input segmentation (.nii.gz)")
    p.add_argument("--o", required=True, help="output brain mask (.nii.gz)")
    p.add_argument("--o_seg", default=None,
                   help="(optional) output cleaned segmentation (.nii.gz)")
    add_param_args(p)
    p.add_argument("--quiet", action="store_true", help="do not print steps")
    args = p.parse_args()

    process_file(args.i, args.o, args.o_seg, verbose=not args.quiet,
                 **params_from_args(args))


if __name__ == "__main__":
    main()
