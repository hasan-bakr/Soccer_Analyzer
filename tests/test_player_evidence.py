from soccer_analyzer.player_tracking.evidence import build_evidence
from soccer_analyzer.player_tracking.posture import Posture, classify


class SyntheticGeometry:
    def reproject_point(self, camera, point):
        x, y, _ = point
        return x * 100, y * 100

    def project_ground_point(self, camera, point):
        return point[0] / 100, point[1] / 100

    def field_to_world_xy(self, point):
        return point


def evidence(box, foreground_boxes=(), observed=True, ground_anchor=(1.25, 2.0)):
    prior = dict(camera_id="cam1", track_id=1, image_shape=(720, 1280),
                 timestamp_s=0.0, observed=True, bbox_xyxy_px=(100, 90, 150, 200))
    current = dict(prior, timestamp_s=0.04, observed=observed, bbox_xyxy_px=box)
    return build_evidence(
        current, prior, SyntheticGeometry(), expected_ground_xy_m=ground_anchor,
        previous_ground_xy_m=ground_anchor, foreground_boxes=foreground_boxes,
        edge_strip_fraction=0.2, occlusion_coverage=0.5,
        ground_tolerance_px=5, elevated_min_height_m=0.2,
    )


def posture(geometry):
    return classify(geometry, edge_tolerance_px=4, prone_max_ratio=1.05,
                    prone_min_width_m=0.95, standing_min_ratio=1.85).posture


def test_box_edges_distinguish_crouch_from_bottom_occlusion():
    assert posture(evidence((100, 125, 150, 200))) == Posture.CROUCH
    blocked = evidence((100, 90, 150, 165), [(90, 145, 160, 210)])
    assert posture(blocked) == Posture.BOT_OCCLUDED


def test_predictions_and_unanchored_ground():
    assert evidence((100, 90, 150, 200), observed=False) is None
    assert not evidence((100, 90, 150, 200), ground_anchor=None).ground_contact
