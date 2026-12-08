import numpy as np
from scipy.ndimage import map_coordinates
import warnings


def compress_segmentations(
    SL,
    SR,
    intensity=20.0,
    sigma=60.0,
    stiffness_left=1.0,
    stiffness_right=1.0,
):
    """
    Compress two 2D segmentations along their irregular
    contact surfaces.

    Parameters
    ----------
    SL : np.ndarray
        Left segmentation. Contact surface on the right.

    SR : np.ndarray
        Right segmentation. Contact surface on the left.

    intensity : float
        Additional approach after first contact, in pixels.

    sigma : float
        Maximum propagation distance of the deformation,
        in pixels.

    stiffness_left : float
        Relative stiffness of the left segmentation.

    stiffness_right : float
        Relative stiffness of the right segmentation.

    Returns
    -------
    segmentation : np.ndarray
        Combined compressed segmentation.

        Background = 0.
        Original label values are preserved.
    """

    SL = np.asarray(SL)
    SR = np.asarray(SR)

    if SL.ndim != 2 or SR.ndim != 2:
        raise ValueError("SL and SR must be 2D arrays.")

    if SL.shape[0] != SR.shape[0]:
        raise ValueError("SL and SR must have the same height.")

    if not np.any(SL) or not np.any(SR):
        raise ValueError("Both segmentations must contain labels.")

    if not np.all(np.isfinite([
        intensity, sigma, stiffness_left, stiffness_right
    ])):
        raise ValueError("Parameters must be finite.")

    if intensity < 0 or sigma <= 0:
        raise ValueError("intensity >= 0 and sigma > 0 required.")

    if stiffness_left <= 0 or stiffness_right <= 0:
        raise ValueError("Stiffness must be positive.")

    H, WL = SL.shape
    _, WR = SR.shape

    # ========================================================
    # 1. FIND THE CONTACT SURFACES
    # ========================================================

    mask_L = SL != 0
    mask_R = SR != 0

    valid_L = mask_L.any(axis=1)
    valid_R = mask_R.any(axis=1)

    valid = valid_L & valid_R

    if not valid.any():
        raise ValueError("No rows with both segmentations.")

    # Rightmost boundary of SL
    surface_L = (
        WL - 1 - np.argmax(mask_L[:, ::-1], axis=1)
    ).astype(float) + 0.5

    # Leftmost boundary of SR
    surface_R = np.argmax(
        mask_R, axis=1
    ).astype(float) - 0.5

    # Opposite boundaries (rigid sides)
    outer_L = np.argmax(
        mask_L, axis=1
    ).astype(float) - 0.5

    outer_R = (
        WR - 1 - np.argmax(mask_R[:, ::-1], axis=1)
    ).astype(float) + 0.5

    # ========================================================
    # 2. MOVE THE SEGMENTATIONS UNTIL FIRST CONTACT
    # ========================================================

    shift = np.max(
        surface_L[valid] - surface_R[valid]
    )

    surface_R_initial = surface_R + shift

    # Initial distance between surfaces
    gap = surface_R_initial - surface_L

    # ========================================================
    # 3. DISTRIBUTE DEFORMATION ACCORDING TO STIFFNESS
    # ========================================================

    weight_L = stiffness_right / (
        stiffness_left + stiffness_right
    )

    weight_R = stiffness_left / (
        stiffness_left + stiffness_right
    )

    # Available deformation depth in each row.
    # The opposite boundaries remain rigid.
    reach_L = np.minimum(sigma, surface_L - outer_L)
    reach_R = np.minimum(sigma, outer_R - surface_R)

    # Prevent folding of the quadratic displacement field.
    max_penetration = np.minimum(
        0.49 * reach_L[valid] / weight_L,
        0.49 * reach_R[valid] / weight_R
    )

    max_intensity = np.min(
        gap[valid] + max_penetration
    )

    if intensity > max_intensity:
        warnings.warn(
            f"Compression reduced from {intensity:.2f} "
            f"to {max_intensity:.2f} pixels to avoid folding."
        )
        intensity = max_intensity

    # Move both objects towards each other.
    translation_L = intensity / 2
    translation_R = shift - intensity / 2

    surface_L_moved = surface_L + translation_L
    surface_R_moved = surface_R + translation_R

    # ========================================================
    # 4. DETECT COLLISIONS
    # ========================================================

    penetration = np.zeros(H, dtype=float)

    penetration[valid] = np.maximum(
        surface_L_moved[valid]
        - surface_R_moved[valid],
        0.0
    )

    # Boundary displacement needed to resolve collisions
    correction_L = -penetration * weight_L
    correction_R = penetration * weight_R

    # ========================================================
    # 5. CREATE LOCAL DISPLACEMENT FIELDS
    # ========================================================

    def deform(seg, surface, correction, reach,
               translation, side, output_x):

        h, w = seg.shape

        # Include pixel edges in the transformation.
        x = np.concatenate((
            [-0.5],
            np.arange(w, dtype=float),
            [w - 0.5]
        ))

        inverse_x = np.zeros(
            (h, len(output_x)), dtype=float
        )

        for y in range(h):

            if side == "left":
                distance = surface[y] - x
            else:
                distance = x - surface[y]

            # Quadratic decay with finite support.
            # Maximum displacement at the contact surface.
            # Exactly zero beyond the deformation reach.
            weight = np.clip(
                1.0 - distance / max(reach[y], 1e-6),
                0.0,
                1.0
            ) ** 2

            displacement = correction[y] * weight

            # Forward transformation
            x_deformed = (
                x + translation + displacement
            )

            # Inverse transformation for image sampling
            inverse_x[y] = np.interp(
                output_x,
                x_deformed,
                x,
                left=-1.0,
                right=w
            )

        grid_y = np.broadcast_to(
            np.arange(h)[:, None],
            inverse_x.shape
        )

        # Padding allows sampling up to the pixel boundaries.
        padded = np.pad(
            seg,
            ((0, 0), (1, 1)),
            mode="constant"
        )

        # Nearest-neighbor interpolation preserves labels.
        return map_coordinates(
            padded,
            [grid_y, inverse_x + 1],
            order=0,
            mode="constant",
            cval=0,
            prefilter=False
        )

    # ========================================================
    # 6. CREATE A COMMON OUTPUT GRID
    # ========================================================

    x_min = int(np.floor(min(
        translation_L,
        translation_R
    ))) - 1

    x_max = int(np.ceil(max(
        WL + translation_L,
        WR + translation_R
    ))) + 1

    output_x = np.arange(x_min, x_max)

    # ========================================================
    # 7. DEFORM BOTH SEGMENTATIONS
    # ========================================================

    SL_deformed = deform(
        SL,
        surface_L,
        correction_L,
        reach_L,
        translation_L,
        side="left",
        output_x=output_x
    )

    SR_deformed = deform(
        SR,
        surface_R,
        correction_R,
        reach_R,
        translation_R,
        side="right",
        output_x=output_x
    )

    # ========================================================
    # 8. MERGE THE SEGMENTATIONS
    # ========================================================

    dtype = np.result_type(SL.dtype, SR.dtype)

    segmentation = SL_deformed.astype(dtype, copy=True)

    # Resolve possible pixel-level ties at the interface.
    # SL takes priority if both labels occupy the same pixel.
    fill = (segmentation == 0) & (SR_deformed != 0)

    segmentation[fill] = SR_deformed[fill]

    # Remove empty horizontal margins
    columns = np.where(
        np.any(segmentation != 0, axis=0)
    )[0]

    if columns.size:
        segmentation = segmentation[
            :, columns[0]:columns[-1] + 1
        ]

    return segmentation