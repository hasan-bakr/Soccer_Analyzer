import pytest

from soccer_analyzer.player_tracking.posture import GeometryEvidence, Posture, classify


@pytest.mark.parametrize("evidence, expected, bot, top", [
    (GeometryEvidence(0, 0, 2.1, ground_contact=True), Posture.NONE, True, True),
    (GeometryEvidence(0, -20, 1.5, bottom_occluder=True), Posture.BOT_OCCLUDED, False, True),
    (GeometryEvidence(20, 0, 1.5, top_occluder=True, ground_contact=True),
     Posture.TOP_OCCLUDED, True, False),
    (GeometryEvidence(20, -20, 1.0, top_occluder=True, bottom_occluder=True),
     Posture.TORSO_ONLY, False, False),
    (GeometryEvidence(20, 0, 1.5, ground_contact=True), Posture.CROUCH, True, False),
    (GeometryEvidence(0, 0, 1.5, ground_contact=True), Posture.CROUCH, True, False),
    (GeometryEvidence(0, 0, 1.5), None, False, False),
    (GeometryEvidence(40, 0, 0.8, ground_contact=True, ground_width_m=1.4),
     Posture.PRONE, True, False),
    (GeometryEvidence(-20, -21, 2.1, elevated_bottom=True), Posture.JUMP, False, False),
    (GeometryEvidence(20, -20, 1.1, bottom_occluder=True), None, False, False),
])
def test_posture_measurements(evidence, expected, bot, top):
    result = classify(evidence, edge_tolerance_px=4, prone_max_ratio=1.05,
                      prone_min_width_m=0.95, standing_min_ratio=1.85)
    if expected is None:
        assert result is None
        return
    assert (result.posture, result.has_valid_bot, result.has_valid_top) == (expected, bot, top)
    assert result.learn_height == (expected == Posture.NONE)
