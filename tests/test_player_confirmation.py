from soccer_analyzer.player_tracking.confirmation import FusionFrame, confirmed_track_starts


def test_confirmation_starts_at_first_supported_frame():
    tracks = {
        8: [FusionFrame(i, True) for i in range(12, 17)],
        27: [FusionFrame(9, True), *[FusionFrame(i, False) for i in range(10, 18)]],
    }
    assert confirmed_track_starts(tracks) == {8: 12}


def test_gaps_and_prediction_only_frames_reset_confirmation():
    frames = [
        FusionFrame(0, True), FusionFrame(1, True), FusionFrame(3, True),
        FusionFrame(4, False), *[FusionFrame(i, True) for i in range(5, 10)],
    ]
    assert confirmed_track_starts({1: frames}) == {1: 5}
