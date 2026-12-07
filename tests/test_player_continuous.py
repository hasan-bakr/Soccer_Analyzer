"""Tests for occlusion- and truncation-aware continuous player fusion."""

from pathlib import Path
import numpy as np
import pytest

from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.player_tracking.association import Config, View, associate, pair_cost
from soccer_analyzer.player_tracking.continuous import update
from soccer_analyzer.player_tracking.filter import PlayerFilter
from soccer_analyzer.player_tracking.identity import StereoIdentities
from soccer_analyzer.player_tracking.posture import Measurement
from soccer_analyzer.player_tracking.stitch import stitch_local_records

SYNTHETIC_CAMERAS = Path(__file__).parent / "fixtures" / "synthetic_cameras.json"
GROUND_ONLY = Measurement(None, True, False, ("u_c", "v_bot"), False)
CONFIG = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25)


@pytest.fixture
def geometry():
    return CameraGeometry.load(SYNTHETIC_CAMERAS)


def _box_for_world(geometry, cam, xy, height_m=1.76, width_px=40.0, bottom_shift_px=0.0):
    foot = geometry.reproject_point(cam, (xy[0], xy[1], 0.0))
    head = geometry.reproject_point(cam, (xy[0], xy[1], height_m * geometry.z_height_sign))
    bot = float(foot[1]) + bottom_shift_px
    top = float(head[1])
    cx = float(foot[0])
    return (cx - width_px / 2, min(top, bot - 1.0), cx + width_px / 2, bot)


def test_cross_reprojection_into_foreground_occluder_recovers_to_clean_camera(geometry):
    true_xy = (18.0, 10.0)
    # Cam1 is truncated upward by 45 px behind a foreground player covering its true foot.
    cam1_box = _box_for_world(geometry, "cam1", true_xy, bottom_shift_px=-45.0)
    cam1_true_foot = geometry.reproject_point("cam1", (*true_xy, 0.0))
    fg_box = (
        cam1_true_foot[0] - 25.0,
        cam1_box[3] - 20.0,
        cam1_true_foot[0] + 25.0,
        cam1_true_foot[1] + 25.0,
    )
    # Cam2 is completely clean and unoccluded at true_xy.
    cam2_box = _box_for_world(geometry, "cam2", true_xy)

    # Start UKF drifted near cam1's wrong projected point so old min(d2) would pick cam1!
    ukf = PlayerFilter(0.0, [21.0, 11.5, 0.0, 0.0, 1.76], np.diag([0.2, 0.2, 1.0, 1.0, 0.01]))
    v1 = View("cam1", 1, 0.04, cam1_box, GROUND_ONLY, overlaps=True, foreground_occluders=(fg_box,))
    v2 = View("cam2", 2, 0.04, cam2_box, GROUND_ONLY, overlaps=False, foreground_occluders=())

    audit = []
    assert update(ukf, geometry, [v1, v2], CONFIG, audit=audit)
    by_cam = {row["camera"]: row for row in audit}
    assert by_cam["cam1"]["truncated"] is True
    assert by_cam["cam1"]["weight"] == 0.0
    assert by_cam["cam2"]["truncated"] is False
    assert by_cam["cam2"]["weight"] >= 0.75
    # UKF should recover substantially toward true_xy (18, 10).
    state, _ = ukf.estimate
    assert np.linalg.norm(state[:2] - np.array(true_xy)) < 1.5


def test_mutual_crouch_does_not_falsely_mark_truncation(geometry):
    # Both cameras see a crouching player (height_m = 1.25 instead of 1.76),
    # with a small benign discrepancy (12 < stereo_d2 <= 60).
    xy1 = (18.0, 10.0)
    xy2 = (18.5, 10.5)
    cam1_box = _box_for_world(geometry, "cam1", xy1, height_m=1.25)
    cam2_box = _box_for_world(geometry, "cam2", xy2, height_m=1.25)
    # Foreground box touching cam1's bottom strip, but cam2's foot is NOT inside it.
    fg_side = (cam1_box[2] - 10.0, cam1_box[3] - 20.0, cam1_box[2] + 30.0, cam1_box[3] + 5.0)

    ukf = PlayerFilter(0.0, [18.2, 10.2, 0.0, 0.0, 1.76], np.diag([0.5, 0.5, 1.0, 1.0, 0.01]))
    v1 = View("cam1", 1, 0.04, cam1_box, GROUND_ONLY, overlaps=True, foreground_occluders=(fg_side,))
    v2 = View("cam2", 2, 0.04, cam2_box, GROUND_ONLY, overlaps=False, foreground_occluders=())

    audit = []
    assert update(ukf, geometry, [v1, v2], CONFIG, audit=audit)
    by_cam = {row["camera"]: row for row in audit}
    assert by_cam["cam1"]["truncated"] is False
    assert by_cam["cam2"]["truncated"] is False


def test_moderate_clean_discrepancy_does_not_zero_closer_camera(geometry):
    # Player is much closer to cam2 than cam1; moderate clean discrepancy (~0.8m).
    xy1 = (30.0, 12.0)
    xy2 = (29.2, 11.4)
    cam1_box = _box_for_world(geometry, "cam1", xy1)
    cam2_box = _box_for_world(geometry, "cam2", xy2)

    # Prior sits right on cam1's point -> old min(d2) would zero out cam2!
    ukf = PlayerFilter(0.0, [30.0, 12.0, 0.0, 0.0, 1.76], np.diag([0.05, 0.05, 1.0, 1.0, 0.01]))
    v1 = View("cam1", 1, 0.04, cam1_box, GROUND_ONLY, overlaps=False)
    v2 = View("cam2", 2, 0.04, cam2_box, GROUND_ONLY, overlaps=False)

    audit = []
    assert update(ukf, geometry, [v1, v2], CONFIG, audit=audit)
    by_cam = {row["camera"]: row for row in audit}
    assert by_cam["cam1"]["weight"] >= 0.65
    assert by_cam["cam2"]["weight"] >= 0.65


def test_severe_discrepancy_selects_by_meter_error(geometry):
    # Cam1 jumped to a completely different player 6 m away; cam2 stays on target.
    cam1_box = _box_for_world(geometry, "cam1", (24.0, 14.0))
    cam2_box = _box_for_world(geometry, "cam2", (18.0, 10.0))

    ukf = PlayerFilter(0.0, [18.1, 10.1, 0.0, 0.0, 1.76], np.diag([0.2, 0.2, 1.0, 1.0, 0.01]))
    v1 = View("cam1", 1, 0.04, cam1_box, GROUND_ONLY, overlaps=False)
    v2 = View("cam2", 2, 0.04, cam2_box, GROUND_ONLY, overlaps=False)

    audit = []
    assert update(ukf, geometry, [v1, v2], CONFIG, audit=audit)
    by_cam = {row["camera"]: row for row in audit}
    assert by_cam["cam1"]["weight"] == 0.0
    assert by_cam["cam2"]["weight"] >= 0.5


def test_ground_sigma_floor_and_head_gate_in_association(geometry):
    # True pair has a modest residual (0.3m); sigma_floor lowers Mahalanobis cost.
    cam1_box = _box_for_world(geometry, "cam1", (18.3, 10.0))
    cam2_box = _box_for_world(geometry, "cam2", (18.0, 10.0))
    v1 = View("cam1", 1, 1.0, cam1_box, GROUND_ONLY)
    v2 = View("cam2", 2, 1.0, cam2_box, GROUND_ONLY)

    cfg_no_floor = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25)
    cfg_floor = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25,
                       ground_sigma_floor_m=0.60)
    cost_raw = pair_cost(geometry, v1, v2, cfg_no_floor)
    cost = pair_cost(geometry, v1, v2, cfg_floor)
    assert np.isfinite(cost) and cost < cost_raw

    # Head height gate rejects pairs whose triangulated top falls outside range.
    cfg_head_ok = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25,
                         ground_sigma_floor_m=0.60, head_height_range_m=(0.0, 2.35))
    cfg_head_strict = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25,
                             ground_sigma_floor_m=0.60, head_height_range_m=(1.5, 2.35))
    assert np.isfinite(pair_cost(geometry, v1, v2, cfg_head_ok))
    assert not np.isfinite(pair_cost(geometry, v1, v2, cfg_head_strict))


def test_min_cost_margin_blocks_ambiguous_crossing_but_allows_distinct_neighbors(geometry):
    cfg = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25,
                 ground_sigma_floor_m=0.60, min_cost_margin=1.5)
    # Two players virtually on top of each other (0.15 m apart) -> ambiguous swap margin!
    close_l = [View("cam1", 1, 1.0, _box_for_world(geometry, "cam1", (18.0, 10.0)), GROUND_ONLY),
               View("cam1", 2, 1.0, _box_for_world(geometry, "cam1", (18.15, 10.0)), GROUND_ONLY)]
    close_r = [View("cam2", 10, 1.0, _box_for_world(geometry, "cam2", (18.0, 10.0)), GROUND_ONLY),
               View("cam2", 20, 1.0, _box_for_world(geometry, "cam2", (18.15, 10.0)), GROUND_ONLY)]
    assert associate(geometry, close_l, close_r, cfg) == []

    # Two clearly separated neighbors (2.0 m apart) -> large 2-opt swap margin -> both accepted!
    sep_l = [View("cam1", 1, 1.0, _box_for_world(geometry, "cam1", (18.0, 10.0)), GROUND_ONLY),
             View("cam1", 2, 1.0, _box_for_world(geometry, "cam1", (20.0, 10.0)), GROUND_ONLY)]
    sep_r = [View("cam2", 10, 1.0, _box_for_world(geometry, "cam2", (18.0, 10.0)), GROUND_ONLY),
             View("cam2", 20, 1.0, _box_for_world(geometry, "cam2", (20.0, 10.0)), GROUND_ONLY)]
    pairs = [(a, b) for a, b, _ in associate(geometry, sep_l, sep_r, cfg)]
    assert sorted(pairs) == [(1, 10), (2, 20)]


def test_swap_guard_prevents_jumped_camera_from_marking_smooth_camera_truncated(geometry):
    # Cam2 stays right on the prior (18.0, 10.0), while cam1 jumped 1.8m away.
    cam2_box = _box_for_world(geometry, "cam2", (18.0, 10.0))
    cam1_jumped_box = _box_for_world(geometry, "cam1", (19.8, 10.6))
    # Even if cam1's jumped point happens to reproject inside a foreground box in cam2:
    reproj = geometry.reproject_point("cam2", (19.8, 10.6, 0.0))
    fg_box = (reproj[0] - 25.0, reproj[1] - 25.0, reproj[0] + 25.0, max(reproj[1] + 25.0, cam2_box[3] + 10.0))

    ukf = PlayerFilter(0.0, [18.0, 10.0, 0.0, 0.0, 1.76], np.diag([0.1, 0.1, 1.0, 1.0, 0.01]))
    v1 = View("cam1", 1, 0.04, cam1_jumped_box, GROUND_ONLY, overlaps=False)
    v2 = View("cam2", 2, 0.04, cam2_box, GROUND_ONLY, overlaps=True, foreground_occluders=(fg_box,))

    audit = []
    assert update(ukf, geometry, [v1, v2], CONFIG, audit=audit)
    by_cam = {row["camera"]: row for row in audit}
    assert by_cam["cam2"]["truncated"] is False
    assert by_cam["cam2"]["weight"] >= 0.5


def test_identity_one_sided_reattach_preserves_global_id():
    identities = StereoIdentities(required_frames=3)
    for frame in range(3):
        identities.update(frame, [(1, 10, 1.0)])
    gid = identities.global_id(0, 1)
    assert gid is not None and identities.global_id(1, 10) == gid

    # Cam1 track #1 breaks and reopens as #99 while cam2 #10 stays alive.
    for frame in range(10, 13):
        identities.update_reattach(frame, 0, [(99, gid)])
    assert identities.global_id(0, 99) == gid
    # Existing bound IDs are never overwritten.
    for frame in range(20, 23):
        identities.update_reattach(frame, 0, [(1, 999)])
    assert identities.global_id(0, 1) == gid


def test_bidirectional_stitcher_merges_gap_and_respects_overlap():
    # Track 1 moves smoothly right for 0.20s, disappears for 0.40s, reappears as Track 2.
    records = []
    for k in range(5):
        t = k * 0.04
        x = 100.0 + 200.0 * t
        records.append({"timestamp_s": t, "players": [
            {"track_id": 1, "observed": True, "bbox_xyxy_px": [x, 100.0, x + 40.0, 220.0]},
            {"track_id": 50, "observed": True, "bbox_xyxy_px": [500.0, 100.0, 540.0, 220.0]},
        ]})
    for k in range(15, 20):
        t = k * 0.04
        x = 100.0 + 200.0 * t
        records.append({"timestamp_s": t, "players": [
            {"track_id": 2, "observed": True, "bbox_xyxy_px": [x, 100.0, x + 40.0, 220.0]},
            {"track_id": 50, "observed": True, "bbox_xyxy_px": [500.0, 100.0, 540.0, 220.0]},
        ]})
    remap = stitch_local_records(records, max_gap_s=0.8)
    assert remap[2] == remap[1]
    assert remap[50] == 50


