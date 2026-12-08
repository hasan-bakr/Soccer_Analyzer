"""Tests for per-frame multi-view 2D-to-3D player detection clustering."""

from pathlib import Path
import numpy as np
import pytest

from soccer_analyzer.geometry import Camera, CameraGeometry
from soccer_analyzer.player_tracking.association import Config, View
from soccer_analyzer.player_tracking.multiview import cluster_frame
from soccer_analyzer.player_tracking.posture import Measurement
from soccer_analyzer.player_tracking.tracker_3d import track_3d

SYNTHETIC_CAMERAS = Path(__file__).parent / "fixtures" / "synthetic_cameras.json"
GROUND_ONLY = Measurement(None, True, False, ("u_c", "v_bot"), False)
CONFIG = Config(1.76, 0.08, 8.0, 0.025, 12.0, 0.45, (1.45, 2.1), 0.25, ground_sigma_floor_m=0.35)


@pytest.fixture
def geometry():
    return CameraGeometry.load(SYNTHETIC_CAMERAS)


def _view_at(geometry, cam, tid, xy, t=1.0):
    foot = geometry.reproject_point(cam, (xy[0], xy[1], 0.0))
    head = geometry.reproject_point(cam, (xy[0], xy[1], 1.76 * geometry.z_height_sign))
    cx = float(foot[0])
    bot = float(foot[1])
    top = min(float(head[1]), bot - 40.0)
    return View(cam, tid, t, (cx - 20.0, top, cx + 20.0, bot), GROUND_ONLY)


def test_cluster_frame_pairs_shared_players_and_keeps_single_camera_player(geometry):
    # Two players seen by both cameras (with completely unrelated local IDs),
    # plus one player seen only by cam1.
    left = [
        _view_at(geometry, "cam1", 101, (15.0, 8.0)),
        _view_at(geometry, "cam1", 102, (22.0, 14.0)),
        _view_at(geometry, "cam1", 103, (35.0, 11.0)),
    ]
    right = [
        _view_at(geometry, "cam2", 999, (22.1, 13.9)),
        _view_at(geometry, "cam2", 888, (15.1, 8.1)),
    ]
    dets = cluster_frame(geometry, left, right, CONFIG, max_ground_dist_m=1.5)
    dual = [d for d in dets if d.is_dual]
    single = [d for d in dets if not d.is_dual]
    assert len(dual) == 2
    assert len(single) == 1
    assert np.linalg.norm(single[0].xy_m - np.array([35.0, 11.0])) < 0.2
    paired_ids = {tuple(v.track_id for v in d.views) for d in dual}
    assert paired_ids == {(101, 888), (102, 999)}


def test_track_3d_tracks_crossing_players_with_scrambled_local_ids(geometry):
    # Two players cross in 3D while local camera IDs are scrambled on every single frame!
    ticks = []
    for k in range(15):
        t = k * 0.04
        p_a = (15.0 + 3.0 * t, 9.0 + 1.5 * t)
        p_b = (15.0 + 3.0 * t, 11.5 - 1.5 * t)
        # Scramble local track IDs completely on every frame
        left = [
            _view_at(geometry, "cam1", 1000 + k * 2, p_a, t),
            _view_at(geometry, "cam1", 2000 + k * 2, p_b, t),
        ]
        right = [
            _view_at(geometry, "cam2", 5000 - k * 3, p_b, t),
            _view_at(geometry, "cam2", 6000 - k * 3, p_a, t),
        ]
        ticks.append((left, right))

    tracks = track_3d(geometry, ticks, CONFIG)
    assert len(tracks) == 2
    for history in tracks.values():
        assert len(history) == 15
        # Verify smooth non-swapping Y progression from start to end
        y_start = history[0].state[1]
        y_end = history[-1].state[1]
        if y_start < 10.0:
            assert y_end > y_start + 0.5
        else:
            assert y_end < y_start - 0.5


def test_cluster_frame_suppresses_far_camera_phantom_near_dual(geometry):
    # Pick a point much closer to cam2 than cam1 in synthetic_cameras.json
    c1_pos = geometry.models["cam1"].camera_center_world[:2]
    c2_pos = geometry.models["cam2"].camera_center_world[:2]
    # Test point near cam2 (far from cam1):
    pt = (float(c2_pos[0]) * 0.7 + float(c1_pos[0]) * 0.3, 10.0)
    # Only 1 box in near camera (cam2), but 2 boxes in far camera (cam1) 0.5m apart!
    left = [
        _view_at(geometry, "cam1", 1, pt),
        _view_at(geometry, "cam1", 2, (pt[0] + 0.5, pt[1])),
    ]
    right = [_view_at(geometry, "cam2", 10, pt)]
    dets = cluster_frame(geometry, left, right, CONFIG, max_ground_dist_m=1.5)
    # Far-camera phantom must be suppressed -> only 1 dual detection!
    assert len(dets) == 1 and dets[0].is_dual


def test_track_3d_does_not_spawn_from_occluded_single_camera_box(geometry):
    # One real dual player + a foreground-occluded single-camera box 2.5m away for 8 frames.
    ticks = []
    for k in range(12):
        t = k * 0.04
        real_l = _view_at(geometry, "cam1", 1, (18.0, 10.0), t)
        real_r = _view_at(geometry, "cam2", 2, (18.0, 10.0), t)
        ghost_base = _view_at(geometry, "cam1", 99, (20.5, 10.0), t)
        gb = ghost_base.bbox_xyxy_px
        fg_box = (gb[0] - 5.0, gb[3] - 25.0, gb[2] + 5.0, gb[3] + 20.0)
        ghost_occ = View(
            "cam1", 99, t, gb, GROUND_ONLY, overlaps=True, foreground_occluders=(fg_box,)
        )
        ticks.append(([real_l, ghost_occ], [real_r]))
    tracks = track_3d(geometry, ticks, CONFIG)
    assert len(tracks) == 1


def _angled_geometry():
    """Two opposite-corner elevated synthetic cameras looking at (20, 11, 0)."""
    g = CameraGeometry()
    g.z_height_sign = 1.0
    K = np.array([[1800.0, 0.0, 1920.0], [0.0, 1800.0, 1080.0], [0.0, 0.0, 1.0]])
    target = np.array([20.0, 11.0, 0.0])
    g.models = {}
    for name, origin in (("cam1", np.array([40.0, 23.0, 7.0])), ("cam2", np.array([0.0, 0.0, 7.0]))):
        fwd = target - origin
        fwd = fwd / np.linalg.norm(fwd)
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
        right = right / np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = -R @ origin
        g.models[name] = Camera(K, np.zeros(5), K, T)
    return g


def test_top_fallback_pairs_occluded_foot_via_head_and_uses_clean_camera_xy():
    geometry = _angled_geometry()
    true_xy = (18.0, 10.0)
    # Cam1 foot is truncated upward by 65 px behind a foreground occluder -> Z=0 fails normal pairing!
    f1 = geometry.reproject_point("cam1", (*true_xy, 0.0))
    h1 = geometry.reproject_point("cam1", (*true_xy, 1.76))
    bot1_trunc = float(f1[1]) - 65.0
    cam1_box = (float(h1[0]) - 20.0, float(h1[1]), float(h1[0]) + 20.0, bot1_trunc)
    fg_box = (cam1_box[0] - 10.0, bot1_trunc - 20.0, cam1_box[2] + 10.0, float(f1[1]) + 20.0)
    v1 = View("cam1", 1, 1.0, cam1_box, GROUND_ONLY, overlaps=True, foreground_occluders=(fg_box,))
    f2 = geometry.reproject_point("cam2", (*true_xy, 0.0))
    h2 = geometry.reproject_point("cam2", (*true_xy, 1.76))
    v2 = View("cam2", 2, 1.0, (float(f2[0]) - 20.0, float(h2[1]), float(f2[0]) + 20.0, float(f2[1])), GROUND_ONLY)

    dets = cluster_frame(geometry, [v1], [v2], CONFIG, max_ground_dist_m=1.8, enable_top_fallback=True)
    assert len(dets) == 1
    assert dets[0].is_dual
    assert dets[0].top_fallback_cam == "cam1"
    assert np.linalg.norm(dets[0].xy_m - np.array(true_xy)) < 0.05


def test_jump_3d_recovers_exact_xy_without_ground_shift():
    geometry = _angled_geometry()
    true_xy = (18.0, 10.0)
    jump_h = 0.55

    def jumped_view(cam, tid, t=1.0):
        foot = geometry.reproject_point(cam, (*true_xy, jump_h))
        head = geometry.reproject_point(cam, (*true_xy, jump_h + 1.76))
        cx = float(foot[0])
        return View(cam, tid, t, (cx - 20.0, float(head[1]), cx + 20.0, float(foot[1])), GROUND_ONLY)

    v1 = jumped_view("cam1", 1)
    v2 = jumped_view("cam2", 2)
    dets = cluster_frame(geometry, [v1], [v2], CONFIG, max_ground_dist_m=1.8, enable_jump_3d=True)
    assert len(dets) == 1
    assert dets[0].is_dual
    assert dets[0].jump_height_m == pytest.approx(jump_h, abs=0.03)
    assert np.linalg.norm(dets[0].xy_m - np.array(true_xy)) < 0.05


def test_views_from_raw_boxes_and_batch_geometry_parity():
    from soccer_analyzer.player_tracking.filter import PlayerFilter
    from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes

    geometry = _angled_geometry()
    pts3 = np.array([[10.0, 8.0, 0.0], [25.0, 12.0, 1.76], [30.0, 15.0, 0.0]])
    batch_uv = geometry.reproject_points("cam1", pts3)
    for i, pt in enumerate(pts3):
        single_uv = geometry.reproject_point("cam1", pt)
        assert np.allclose(batch_uv[i], single_uv, atol=1e-9)

    batch_und = geometry.undistort_image_points("cam1", batch_uv)
    for i, uv in enumerate(batch_uv):
        single_und = geometry.undistort_image_point("cam1", uv)
        assert np.allclose(batch_und[i], single_und, atol=1e-10)

    views = views_from_raw_boxes(
        "cam1", 1.0,
        [(100, 100, 140, 220), (130, 120, 170, 260)],
        scores=[0.9, 0.85],
    )
    assert len(views) == 2
    assert views[0].overlaps and views[1].overlaps
    assert len(views[0].foreground_occluders) == 1
    assert len(views[1].foreground_occluders) == 0

    ukf = PlayerFilter(1.0, [10.0, 8.0, 0.5, -0.2, 1.76], np.eye(5))
    cloned = ukf.copy()
    cloned.states[0, 0] += 5.0
    assert ukf.states[0, 0] == pytest.approx(10.0)





