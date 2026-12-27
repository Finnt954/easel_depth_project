import numpy as np

from depth_utils import clean_heightmap, flatten_background, normalize_depth

Y, X = np.mgrid[-100:101, -100:101]
RADIUS = np.hypot(X, Y)


def test_closest_point_is_brightest_for_both_kinds_of_model():
    distance = np.array([[1.0, 2.0], [4.0, 5.0]])  # meters; top left is closest
    assert normalize_depth(distance, larger_is_farther=True)[0, 0] == 1
    assert normalize_depth(1 / distance, larger_is_farther=False)[0, 0] == 1


def test_flat_depth_map_gives_an_empty_heightmap():
    height = normalize_depth(np.ones((50, 50)), True)
    assert not height.any()
    assert not clean_heightmap(height).any()


def test_tilted_background_is_leveled():
    assert np.allclose(flatten_background(0.002 * X + 0.001 * Y), 0, atol=1e-6)


def test_background_is_removed_on_a_tilted_board():
    height = 0.002 * X + 0.5 * (RADIUS < 60)
    cleaned = clean_heightmap(height)
    assert not cleaned[RADIUS > 70].any()
    assert (cleaned[RADIUS < 50] > 0).all()


def test_grooves_are_kept_instead_of_cut_out():
    height = 0.6 * (RADIUS < 70)
    groove = (RADIUS > 35) & (RADIUS < 45)
    height[groove] = 0.1
    cleaned = clean_heightmap(height)
    assert (cleaned[groove] > 0).all()
    assert cleaned[100, 140] < cleaned[100, 160]  # groove is below the rim


def test_separate_objects_are_both_kept():
    left, right = np.hypot(X + 50, Y) < 25, np.hypot(X - 50, Y) < 25
    cleaned = clean_heightmap(0.5 * (left | right))
    assert cleaned[100, 50] > 0 and cleaned[100, 150] > 0


def test_smoothing_uses_2d_neighbors():
    # A symmetric subject must stay symmetric in both directions.
    cleaned = clean_heightmap(np.clip(1 - RADIUS / 70, 0, 1))
    assert np.allclose(cleaned, cleaned.T, atol=1e-3)
