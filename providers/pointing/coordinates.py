def point_to_pixels(point, coords_format, width, height):
    if coords_format == "yx_norm_1000":
        from features_markers.bbox_providers.gemini_bbox_provider import denormalize_yx_point_to_xy_pixels
        return denormalize_yx_point_to_xy_pixels(point, width, height)
    x, y = float(point[0]), float(point[1])
    if coords_format == "xy_norm_1000":
        if not width or not height or not (0 <= x <= 1000 and 0 <= y <= 1000):
            raise ValueError("Expected an image size and [x, y] normalized to 0-1000")
        return x * (width - 1) / 1000, y * (height - 1) / 1000
    return x, y
