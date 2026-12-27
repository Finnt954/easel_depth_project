"""Turn raw depth model output into a heightmap for CNC carving."""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


def normalize_depth(depth, larger_is_farther):
    """Scale depth to 0-1, where 1 is always the point closest to the camera.

    Depth Anything v2 outputs relative inverse depth (closer = larger).
    ZoeDepth and Depth Pro output distance in meters (closer = smaller), so
    their maps have to be flipped. Without this they would carve inside out.
    """
    depth = np.asarray(depth, dtype=np.float32)
    low, high = depth.min(), depth.max()
    if high == low:  # a completely flat map; avoid dividing by zero
        return np.zeros_like(depth)
    normalized = (depth - low) / (high - low)
    return 1 - normalized if larger_is_farther else normalized


def clean_heightmap(height, threshold=0.21, median_size=5, sigma=1.5, floor=0.35):
    """Remove the background, smooth the subject, and rescale it to floor-1.

    The filters run on the full 2D image. Running them on height[mask] would
    flatten the subject into a 1D list and blend pixels that aren't neighbors.
    """
    mask = height >= threshold
    cleaned = np.zeros_like(height)
    if not mask.any():
        return cleaned

    smooth = median_filter(height, size=median_size)
    smooth = gaussian_filter(smooth, sigma=sigma)

    subject = smooth[mask]
    low, high = subject.min(), subject.max()
    if high == low:
        cleaned[mask] = 1.0
    else:
        cleaned[mask] = floor + (subject - low) / (high - low) * (1 - floor)
    return cleaned
