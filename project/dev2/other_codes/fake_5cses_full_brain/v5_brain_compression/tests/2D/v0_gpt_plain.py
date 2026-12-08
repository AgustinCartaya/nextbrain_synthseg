import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import map_coordinates


# ============================================================
# PARAMETERS
# ============================================================

height = 256
width = 256

num_labels = 40

intensity = 35.0   # Maximum compression parameter (pixels)
sigma = 60.0       # Spatial extent of deformation (pixels)

seed = 42


# ============================================================
# 1. GENERATE SYNTHETIC SEGMENTATION
# ============================================================

def generate_segmentation(height, width, num_labels, seed=42):

    rng = np.random.default_rng(seed)

    y, x = np.indices((height, width))

    cy = (height - 1) / 2

    # Semi-elliptical object.
    # x = 0 corresponds to the contact surface.
    mask = (
        (x / (width * 0.85)) ** 2
        + ((y - cy) / (height * 0.45)) ** 2
    ) <= 1

    # Generate random seed points inside the object
    coordinates = np.argwhere(mask)

    indices = rng.choice(
        len(coordinates),
        size=num_labels,
        replace=False
    )

    points = coordinates[indices]

    # Voronoi regions
    distances = (
        (y[..., None] - points[:, 0]) ** 2
        + (x[..., None] - points[:, 1]) ** 2
    )

    segmentation = np.argmin(
        distances, axis=-1
    ).astype(np.int32) + 1

    segmentation[~mask] = 0

    return segmentation


# ============================================================
# 2. LOCAL COMPRESSION
# ============================================================

def compress_segmentation(segmentation, intensity, sigma):

    if sigma <= 0:
        raise ValueError("sigma must be positive")

    if not 0 <= intensity < sigma:
        raise ValueError(
            "intensity must be between 0 and sigma"
        )

    h, w = segmentation.shape

    # Distance from the contact surface
    x = np.arange(w, dtype=np.float64)

    # Forward transformation
    x_deformed = x - intensity * (
        1 - np.exp(-x / sigma)
    )

    # Compute the inverse transformation
    x_inverse = np.interp(
        x,
        x_deformed,
        x,
        right=w + 1
    )

    # Sampling coordinates
    grid_y, grid_x = np.meshgrid(
        np.arange(h),
        x_inverse,
        indexing="ij"
    )

    # Nearest-neighbor interpolation preserves labels
    deformed = map_coordinates(
        segmentation,
        [grid_y, grid_x],
        order=0,
        mode="constant",
        cval=0
    )

    return deformed


# ============================================================
# 3. GENERATE TWO DIFFERENT SEGMENTATIONS
# ============================================================

seg_left = generate_segmentation(
    height, width, num_labels, seed=seed
)

seg_right = generate_segmentation(
    height, width, num_labels, seed=seed + 1
)

# Assign different labels to each segmentation
seg_right[seg_right > 0] += num_labels


# ============================================================
# 4. APPLY COMPRESSION
# ============================================================

seg_left_deformed = compress_segmentation(
    seg_left, intensity, sigma
)

seg_right_deformed = compress_segmentation(
    seg_right, intensity, sigma
)


# ============================================================
# 5. COMBINE BOTH SEGMENTATIONS
# ============================================================

# Flip the left segmentation so that both objects
# face the central vertical contact axis.

original = np.concatenate(
    [np.fliplr(seg_left), seg_right],
    axis=1
)

deformed = np.concatenate(
    [np.fliplr(seg_left_deformed), seg_right_deformed],
    axis=1
)


# ============================================================
# 6. VISUALIZATION
# ============================================================

from matplotlib.colors import ListedColormap

rng = np.random.default_rng(123)

colors = rng.uniform(
    0.2, 1.0,
    size=(2 * num_labels + 1, 3)
)

colors[0] = [0, 0, 0]

cmap = ListedColormap(colors)

fig, axes = plt.subplots(2, 1, figsize=(12, 9))

for ax, seg, title in zip(
    axes,
    [original, deformed],
    ["Original segmentations", "Compressed segmentations"]
):
    ax.imshow(
        seg,
        cmap=cmap,
        interpolation="nearest",
        vmin=0,
        vmax=2 * num_labels
    )

    ax.axvline(
        width - 0.5,
        color="white",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# 7. ANALYZE THE DEFORMATION
# ============================================================

x = np.arange(width, dtype=float)

displacement = -intensity * (
    1 - np.exp(-x / sigma)
)

jacobian = 1 - (
    intensity / sigma
) * np.exp(-x / sigma)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(x, displacement)
axes[0].set_title("Displacement field")
axes[0].set_xlabel("Distance from contact (pixels)")
axes[0].set_ylabel("Displacement (pixels)")
axes[0].grid(alpha=0.3)

axes[1].plot(x, jacobian)
axes[1].axhline(1, linestyle="--", color="gray")
axes[1].set_title("Local compression (Jacobian)")
axes[1].set_xlabel("Distance from contact (pixels)")
axes[1].set_ylabel("Jacobian determinant")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("Minimum Jacobian:", jacobian.min())