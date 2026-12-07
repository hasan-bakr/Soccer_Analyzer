import pytest

from soccer_analyzer.player_tracking.identity import StereoIdentities


def test_stereo_votes_reset_after_gap_and_conflicts_do_not_replace_id():
    identities = StereoIdentities()
    pair = [(2, 9, 0.1)]
    for frame in range(4):
        assert identities.update(frame, pair) == {}
    for frame in range(5, 9):
        assert identities.update(frame, pair) == {}
    assert identities.update(9, pair) == {(2, 9): 1}

    for frame in range(10, 16):
        assert identities.update(frame, [(2, 10, 0.05), (3, 9, 0.06)]) == {}
    assert identities.global_id(0, 2) == identities.global_id(1, 9) == 1
    assert identities.global_id(1, 10) is None


def test_invalid_assignments_leave_tick_available():
    identities = StereoIdentities(required_frames=1)
    with pytest.raises(ValueError, match="one-to-one"):
        identities.update(0, [(2, 9, 0.1), (2, 8, 0.2)])
    assert identities.update(0, [(2, 9, 0.1)]) == {(2, 9): 1}
