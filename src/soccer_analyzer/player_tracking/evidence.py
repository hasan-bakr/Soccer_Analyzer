"""Build posture evidence from observed boxes and calibrated scene geometry."""

from math import dist, isfinite

from .posture import GeometryEvidence


def _strip_coverage(strip, box):
    left, top, right, bottom = strip
    width = max(0, min(right, box[2]) - max(left, box[0]))
    height = max(0, min(bottom, box[3]) - max(top, box[1]))
    return width * height / ((right - left) * (bottom - top))


def build_evidence(
    current, previous, geometry, *, expected_ground_xy_m=None,
    previous_ground_xy_m=None, stereo_bottom_height_m=None, wall_occluders=(),
    foreground_boxes=(), edge_strip_fraction, occlusion_coverage,
    ground_tolerance_px, elevated_min_height_m,
):
    """Build evidence for one native-pixel observation with a preceding observation.

    Ground anchors are independent metric world coordinates. Foreground boxes
    and projected wall silhouettes must already be confirmed as nearer than
    the target by the caller. A stereo height requires an associated, vetted
    bottom observation from both cameras.
    """
    if not current["observed"] or not previous["observed"]:
        return None
    for field in ("camera_id", "track_id", "image_shape"):
        if current[field] != previous[field]:
            raise ValueError(f"Observation mismatch: {field}")
    if current["timestamp_s"] <= previous["timestamp_s"]:
        raise ValueError("Previous observation must precede current observation")
    if not (0 < edge_strip_fraction <= 0.5 and 0 < occlusion_coverage <= 1
            and ground_tolerance_px > 0 and elevated_min_height_m > 0):
        raise ValueError("Invalid geometry thresholds")

    camera = current["camera_id"]
    left, top, right, bottom = current["bbox_xyxy_px"]
    _, prior_top, _, prior_bottom = previous["bbox_xyxy_px"]
    height, _ = current["image_shape"]
    strip_height = edge_strip_fraction * (bottom - top)
    top_strip = (left, top, right, top + strip_height)
    bottom_strip = (left, bottom - strip_height, right, bottom)
    occluders = (*foreground_boxes, *wall_occluders)
    top_occluder = top <= 0 or any(
        _strip_coverage(top_strip, box) >= occlusion_coverage for box in occluders
    )
    bottom_occluder = bottom >= height or any(
        _strip_coverage(bottom_strip, box) >= occlusion_coverage for box in occluders
    )

    ground_contact = False
    vertical_shift = 0.0
    if expected_ground_xy_m is not None:
        expected_pixel = geometry.reproject_point(camera, (*expected_ground_xy_m, 0.0))
        ground_contact = (
            not bottom_occluder
            and dist(((left + right) / 2, bottom), expected_pixel) <= ground_tolerance_px
        )
        if previous_ground_xy_m is not None:
            prior_pixel = geometry.reproject_point(camera, (*previous_ground_xy_m, 0.0))
            if isfinite(expected_pixel[1]) and isfinite(prior_pixel[1]):
                vertical_shift = expected_pixel[1] - prior_pixel[1]

    ground_width = None
    if ground_contact:
        try:
            endpoints = [
                geometry.field_to_world_xy(geometry.project_ground_point(camera, point))
                for point in ((left, bottom), (right, bottom))
            ]
        except ValueError:
            pass
        else:
            ground_width = dist(*endpoints)

    return GeometryEvidence(
        top_delta_px=top - prior_top - vertical_shift,
        bottom_delta_px=bottom - prior_bottom - vertical_shift,
        height_to_width=(bottom - top) / (right - left),
        top_occluder=top_occluder,
        bottom_occluder=bottom_occluder,
        ground_contact=ground_contact,
        ground_width_m=ground_width,
        elevated_bottom=(stereo_bottom_height_m is not None
                         and stereo_bottom_height_m >= elevated_min_height_m),
    )
