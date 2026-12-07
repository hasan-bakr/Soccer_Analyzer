import pytest

from soccer_analyzer.player_tracking.local import LocalPlayerTracker


def detection(x, score=0.9):
    return {"box": [x, 100, x + 40, 210], "score": score}


def test_short_gap_keeps_identity_and_separates_cameras():
    cam1 = LocalPlayerTracker("cam1", (720, 1280))
    cam2 = LocalPlayerTracker("cam2", (1080, 1920))
    first, = cam1.update([detection(100)], 1.0)
    cam1.update([detection(110)], 1.1)
    predicted, = cam1.update([], 1.2)
    back, = cam1.update([detection(140, 0.35)], 1.4)
    other, = cam2.update([detection(500)], 1.0)
    assert not predicted["observed"]
    assert predicted["bbox_xyxy_px"][0] == pytest.approx(120)
    assert back["observed"] and back["track_id"] == first["track_id"]
    assert back["timestamp_s"] == 1.4 and back["image_shape"] == (720, 1280)
    assert other["camera_id"] == "cam2" and other["image_shape"] == (1080, 1920)
    assert cam1.update([], 2.0) == []


def test_crossing_players_keep_ids():
    tracker = LocalPlayerTracker("cam1", (720, 1280))
    first, second = tracker.update([detection(100), detection(180)], 0.0)
    tracker.update([detection(125), detection(155)], 0.1)
    tracker.update([detection(145), detection(135)], 0.2)
    moved = {row["track_id"]: row for row in
             tracker.update([detection(110), detection(170)], 0.3)}
    assert moved[first["track_id"]]["bbox_xyxy_px"][0] == 170
    assert moved[second["track_id"]]["bbox_xyxy_px"][0] == 110
    with pytest.raises(ValueError, match="strictly increasing"):
        tracker.update([], 0.3)


def test_ambiguous_detection_splits_instead_of_reusing_old_identity():
    tracker = LocalPlayerTracker("cam1", (720, 1280))
    first = tracker.update([detection(100), detection(120)], 0)
    merged, = tracker.update([detection(110)], .04)
    assert merged["track_id"] not in {row["track_id"] for row in first}


def test_metric_ground_cost_penalizes_unphysical_motion():
    tracker = LocalPlayerTracker("cam1", (720, 1280), ground_project=lambda p: p)
    first, = tracker.update([detection(100)], 0)
    rows = tracker.update([detection(110)], .04)
    observed, = [row for row in rows if row["observed"]]
    assert observed["track_id"] != first["track_id"]


def test_recovery_replays_irregular_missing_ticks_and_preserves_real_box():
    tracker = LocalPlayerTracker("cam1", (720, 1280))
    first, = tracker.update([detection(100)], 0)
    tracker.update([detection(105)], .1)
    for timestamp in (.14, .23, .3):
        predicted, = tracker.update([], timestamp)
        assert not predicted["observed"]
    recovered, = tracker.update([detection(110)], .35)
    assert recovered["observed"]
    assert recovered["track_id"] == first["track_id"]
    assert recovered["bbox_xyxy_px"][0] == 110
    prediction, = tracker.update([], .4)
    assert 110 < prediction["bbox_xyxy_px"][0] < 112.5


def test_overlap_duplicate_does_not_open_a_third_track():
    tracker = LocalPlayerTracker("cam1", (720, 1280))
    first = tracker.update([
        {"box": [100, 100, 220, 280], "score": .9},
        {"box": [170, 130, 290, 310], "score": .9},
    ], 0.)
    rows = tracker.update([
        {"box": [100, 100, 220, 280], "score": .24},
        {"box": [170, 130, 290, 310], "score": .9},
        {"box": [104, 103, 148, 277], "score": .61},
    ], .04)
    assert {row["track_id"] for row in rows} == {row["track_id"] for row in first}


def test_two_tracks_keep_ids_when_three_boxes_compete():
    tracker = LocalPlayerTracker("cam1", (720, 1280), high_score=.4)
    first = tracker.update([
        {"box": [100, 100, 220, 280], "score": .9},
        {"box": [170, 130, 290, 310], "score": .9},
    ], 0.)
    second = tracker.update([
        {"box": [103, 101, 220, 281], "score": .24},
        {"box": [173, 131, 290, 311], "score": .90},
        {"box": [104, 103, 148, 277], "score": .61},
    ], .04)
    assert [r["track_id"] for r in second] == [r["track_id"] for r in first]
    assert [r["confidence"] for r in second] == [.24, .90]
    assert all(r["observed"] for r in second)


def test_coast_on_ambiguity_preserves_crossing_identities():
    tracker = LocalPlayerTracker("cam1", (720, 1280), coast_on_ambiguity=True)
    first = tracker.update([detection(100), detection(140)], 0.0)
    id_right, id_left = first[0]["track_id"], first[1]["track_id"]
    tracker.update([detection(110), detection(130)], 0.04)
    # Single merged/contested detection right at the crossing midpoint -> both coast, no 3rd ID!
    mid = tracker.update([detection(120)], 0.08)
    assert {r["track_id"] for r in mid} == {id_right, id_left}
    assert all(not r["observed"] for r in mid)
    # Players separate -> original IDs re-attach cleanly in their motion directions!
    after = {r["track_id"]: r for r in tracker.update([detection(130), detection(110)], 0.12)}
    assert after[id_right]["observed"] and after[id_right]["bbox_xyxy_px"][0] == 130
    assert after[id_left]["observed"] and after[id_left]["bbox_xyxy_px"][0] == 110


def test_bottom_truncation_does_not_shoot_vertical_velocity():
    tracker = LocalPlayerTracker("cam1", (720, 1280))
    first, = tracker.update([{"box": [100, 100, 150, 260], "score": 0.9}], 0.0)
    tracker.update([{"box": [102, 100, 152, 260], "score": 0.9}], 0.04)
    # Bottom suddenly jumps up by 55 px while top stays at 100 (partial foot occlusion).
    tracker.update([{"box": [104, 100, 154, 205], "score": 0.9}], 0.08)
    predicted, = tracker.update([], 0.12)
    assert not predicted["observed"]
    # Without velocity guard, predicted y1 would shoot ~25-30 px upward; with guard it stays near 100.
    assert abs(predicted["bbox_xyxy_px"][1] - 100.0) < 5.0


def test_coasting_track_blocks_duplicate_clone_id():
    # Ground project penalizes a sudden bottom jump so track #1 coasts for 1 frame;
    # the detection sitting on top of #1's prediction must NOT open a duplicate clone ID #2.
    def strict_ground(pt):
        return (pt[0] * 0.01, pt[1] * 0.5)

    tracker = LocalPlayerTracker("cam1", (720, 1280), ground_project=strict_ground,
                                 coast_on_ambiguity=True)
    first, = tracker.update([{"box": [200, 100, 280, 240], "score": 0.92}], 0.0)
    tracker.update([{"box": [210, 100, 290, 240], "score": 0.92}], 0.04)
    # Bottom shifts by 15 px -> strict_ground rejects match, #1 coasts at [220, 100, 300, 240].
    rows = tracker.update([{"box": [218, 99, 298, 255], "score": 0.93}], 0.08)
    assert {r["track_id"] for r in rows} == {first["track_id"]}


