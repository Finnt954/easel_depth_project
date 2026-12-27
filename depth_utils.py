"""Turn raw depth model output into a heightmap for CNC carving."""
import numpy as np
from scipy.ndimage import (
    binary_dilation, binary_erosion, binary_fill_holes, binary_opening,
    gaussian_filter, label, median_filter,
)


def normalize_depth(depth, larger_is_farther):
    """Scale depth to 0-1, where 1 is always the point closest to the camera.

    Depth Anything v2 outputs relative inverse depth (closer = larger).
    ZoeDepth and Depth Pro output distance (closer = smaller), so their maps
    have to be flipped. Without this they would carve inside out.
    """
    depth = np.asarray(depth, dtype=np.float32)
    low, high = depth.min(), depth.max()
    if high == low:  # a completely flat map; avoid dividing by zero
        return np.zeros_like(depth)
    normalized = (depth - low) / (high - low)
    return 1 - normalized if larger_is_farther else normalized


def flatten_background(height):
    """Fit a plane to the outer edge of the image and subtract it.

    Models often see a flat board as slightly tilted. This levels it.
    """
    rows, cols = height.shape
    y, x = np.mgrid[0:rows, 0:cols] / max(rows, cols)
    margin = max(1, round(0.04 * min(rows, cols)))
    edge = np.ones(height.shape, dtype=bool)
    edge[margin:-margin, margin:-margin] = False

    points = np.column_stack([x[edge], y[edge], np.ones(edge.sum())])
    a, b, c = np.linalg.lstsq(points, height[edge], rcond=None)[0]
    return height - (a * x + b * y + c)


def otsu_threshold(values):
    """Find the cutoff that best splits the values into two groups."""
    counts, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(counts)[:-1]
    above = counts.sum() - below
    sums = np.cumsum(counts * centers)
    mean_below = sums[:-1] / below
    mean_above = (sums[-1] - sums[:-1]) / above
    return centers[np.argmax(below * above * (mean_below - mean_above) ** 2)]


def find_subject(height, strictness=0.8):
    """Return a True/False mask of the carving.

    A pixel counts if it is high overall or higher than the area around it.
    The second check catches thin raised edges on an uneven background.
    """
    size = min(height.shape)
    local = height - gaussian_filter(height, 0.04 * size)
    mask = (height > strictness * otsu_threshold(height)) | (
        local > strictness * otsu_threshold(local)
    )

    # Close small gaps in the outline, fill the inside, and remove specks.
    gap = max(1, round(0.008 * size))
    mask = binary_fill_holes(binary_dilation(mask, iterations=gap))
    mask = binary_erosion(mask, iterations=gap, border_value=1)
    mask = binary_opening(mask, iterations=max(1, round(0.006 * size)))

    regions, count = label(mask)
    if count == 0:
        return mask
    areas = np.bincount(regions.ravel())
    areas[0] = 0  # region 0 is the background

    # Leftover background usually touches the image edge, so skip those
    # regions unless nothing else is big enough to be the subject.
    border = np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]])
    inner = areas.copy()
    inner[np.unique(border)] = 0
    if inner.max() >= 0.01 * mask.size:
        areas = inner
    return np.isin(regions, np.flatnonzero(areas >= max(1, 0.05 * areas.max())))


def clean_heightmap(height, detail=1.5, floor=0.2):
    """Remove the background, smooth noise, and sharpen the carved detail.

    detail: how strongly to boost ridges and grooves (0 = leave as is).
    floor: height of the lowest part of the subject; the background is 0.
    """
    if height.max() == height.min():
        return np.zeros_like(height)

    size = min(height.shape)
    # The filters run on the full 2D image. Filtering height[mask] would
    # flatten it into a 1D list and blend pixels that aren't neighbors.
    smooth = median_filter(flatten_background(height), size=5)
    smooth = gaussian_filter(smooth, sigma=max(0.7, size / 450))

    mask = find_subject(smooth)
    cleaned = np.zeros_like(height)
    if not mask.any():
        return cleaned

    # Compare each point with the average height around it, counting only the
    # subject so that the background doesn't create a halo at the edges.
    radius = 0.04 * size
    weight = gaussian_filter(mask.astype(float), radius)
    average = gaussian_filter(np.where(mask, smooth, 0), radius) / np.maximum(weight, 1e-6)
    sharpened = smooth + detail * (smooth - average)

    low, high = np.percentile(sharpened[mask], [0.5, 99.9])
    if high == low:
        cleaned[mask] = 1.0
        return cleaned
    scaled = np.clip((sharpened[mask] - low) / (high - low), 0, 1)
    cleaned[mask] = floor + scaled * (1 - floor)
    return cleaned
