import numpy as np

from depth_utils import clean_heightmap, normalize_depth


def test_closest_point_is_brightest_for_both_kinds_of_model():
    distance = np.array([[1.0, 2.0], [4.0, 5.0]])  # meters; top left is closest
    inverse = 1 / distance
    assert normalize_depth(distance, larger_is_farther=True)[0, 0] == 1
    assert normalize_depth(inverse, larger_is_farther=False)[0, 0] == 1


def test_flat_depth_map_does_not_divide_by_zero():
    assert not normalize_depth(np.ones((4, 4)), True).any()


def test_background_is_removed_and_subject_is_rescaled():
    height = np.full((40, 40), 0.1)
    height[10:30, 10:30] = np.linspace(0.5, 1, 20)
    cleaned = clean_heightmap(height)
    assert cleaned[0, 0] == 0
    subject = cleaned[10:30, 10:30]
    assert np.isclose(subject.min(), 0.35) and np.isclose(subject.max(), 1)


def test_smoothing_uses_2d_neighbors():
    # A symmetric subject must stay symmetric. Filtering height[mask] as a 1D
    # list smooths along rows only, which breaks this.
    y, x = np.mgrid[-20:21, -20:21]
    height = np.clip(1 - np.hypot(x, y) / 20, 0, 1)
    cleaned = clean_heightmap(height)
    assert np.allclose(cleaned, cleaned.T, atol=1e-6)


def test_all_background_returns_zeros():
    assert not clean_heightmap(np.zeros((5, 5))).any()
