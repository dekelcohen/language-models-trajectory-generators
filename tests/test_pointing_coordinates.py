import pytest

from providers.pointing.coordinates import point_to_pixels


def test_qwen4_normalized_xy_maps_to_original_image_pixels():
    assert point_to_pixels([800, 250], "xy_norm_1000", 801, 361) == (640, 90)
    assert point_to_pixels([1000, 1000], "xy_norm_1000", 801, 361) == (800, 360)
    assert point_to_pixels([80, 25], "xy_pixels", 801, 361) == (80, 25)


@pytest.mark.parametrize("point", [[1001, 200], [200, -1], [float("nan"), 200]])
def test_qwen4_rejects_invalid_normalized_points(point):
    with pytest.raises(ValueError):
        point_to_pixels(point, "xy_norm_1000", 801, 361)
