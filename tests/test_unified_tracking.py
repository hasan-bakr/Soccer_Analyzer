"""Synthetic unit tests for unified Ball + Player tracking."""

import numpy as np

from soccer_analyzer.unified import extract_frame_detections, track_match
from test_player_multiview import _angled_geometry


def test_unified_tracks_ball_and_players_from_shared_detections():
    geometry = _angled_geometry()
    geometry.field_length_m = 40.0
    geometry.field_width_m = 20.0
    ball_rows = []
    player_ticks = []

    for frame_idx in range(15):
        t = frame_idx / 25.0
        ball_xyz = (12.0 + 4.0 * t, 10.0 + 1.5 * t, 0.2)
        p1_xy = (10.0 + 1.2 * t, 6.0)
        p2_xy = (25.0 - 0.8 * t, 14.0)

        cam_boxes = {}
        for cam in ("cam1", "cam2"):
            rows = []
            # Ball (class 0)
            bu, bv = geometry.reproject_point(cam, (ball_xyz[0], ball_xyz[1], ball_xyz[2] * geometry.z_height_sign))
            rows.append([bu - 8, bv - 8, bu + 8, bv + 8, 0.92, 0.0])
            # Two players (class 1)
            for px, py in (p1_xy, p2_xy):
                fu, fv = geometry.reproject_point(cam, (px, py, 0.0))
                hu, hv = geometry.reproject_point(cam, (px, py, 1.76 * geometry.z_height_sign))
                rows.append([fu - 20, hv, fu + 20, fv, 0.88, 1.0])
            cam_boxes[cam] = np.asarray(rows, dtype=float)

        ball_row, tick = extract_frame_detections(geometry, t, cam_boxes)
        ball_rows.append(ball_row)
        player_ticks.append(tick)

    result = track_match(geometry, ball_rows, player_ticks, parallel=False)
    assert len(result.ball_frames) == 15
    valid_ball = [r for r in result.ball_frames if r.get("xyz_m") is not None]
    assert len(valid_ball) >= 12
    assert len({gid for gid, _ in result.player_tracks}) == 2


def test_player_trap_prevents_ball_out_of_bounds_boomerang():
    from soccer_analyzer.unified import track_ball_offline

    geometry = _angled_geometry()
    geometry.field_length_m = 40.0
    geometry.field_width_m = 20.0

    # Ball flies rapidly at Vx=+18 m/s toward a player at (30, 14), disappears for 20 frames
    # behind the player (trapped), then reappears stationary at (31, 15).
    ball_rows = []
    player_positions = {}
    for f in range(45):
        t = f / 25.0
        player_positions[f] = [(30.5, 14.5)]
        if f < 10:
            bx = 22.0 + 18.0 * t
            by = 14.0
            bz = 0.2
            obs = []
            for cam in ("cam1", "cam2"):
                u, v = geometry.reproject_point(cam, (bx, by, bz * geometry.z_height_sign))
                obs.append({"camera_id": cam, "pixel_xy": [float(u), float(v)], "confidence": 0.95})
            ball_rows.append({"timestamp_s": t, "observations": obs, "stereo_seed": [bx, by, bz]})
        elif f < 30:
            # Hidden behind G10's legs
            ball_rows.append({"timestamp_s": t, "observations": []})
        else:
            bx, by, bz = 31.0, 15.0, 0.0
            obs = []
            for cam in ("cam1", "cam2"):
                u, v = geometry.reproject_point(cam, (bx, by, bz * geometry.z_height_sign))
                obs.append({"camera_id": cam, "pixel_xy": [float(u), float(v)], "confidence": 0.95})
            ball_rows.append({"timestamp_s": t, "observations": obs, "stereo_seed": [bx, by, bz]})

    merged = track_ball_offline(geometry, ball_rows, player_positions_by_frame=player_positions)
    xs = [
        float(r.get("offline", {}).get("smoothed_x", r["xyz_m"])[0])
        for r in merged
        if r.get("offline", {}).get("smoothed_x", r.get("xyz_m")) is not None
    ]
    assert xs
    # Must NOT boomerang out of the pitch (X > 40.75 m)
    assert max(xs) <= 40.75


def test_ball_allowed_between_white_line_and_physical_wall():
    from soccer_analyzer.unified import _episode_has_boomerang, load_wall_bounds

    x_bounds, y_bounds = load_wall_bounds("assets/scenes/futsal_final_v1/scene.json")
    assert x_bounds[0] < -1.0 and x_bounds[1] > 42.5
    assert y_bounds[0] < -0.5 and y_bounds[1] > 23.5

    # Ball outside white lines (x = -1.2 m, y = 24.0 m) but inside physical wall is valid
    in_runoff = [
        {"timestamp_s": 0.0, "smoothed_x": [-1.2, 24.0, 0.0, 0.0, 0.0, 0.0]},
        {"timestamp_s": 0.04, "smoothed_x": [-1.3, 24.1, 0.0, 0.0, 0.0, 0.0]},
    ]
    assert not _episode_has_boomerang(in_runoff, x_bounds, y_bounds)

    # Ball way past physical wall (x = 46.5 m) is still flagged
    past_wall = [
        {"timestamp_s": 0.0, "smoothed_x": [46.5, 12.0, 1.0, 0.0, 0.0, 0.0]},
    ]
    assert _episode_has_boomerang(past_wall, x_bounds, y_bounds)


def test_ball_3d_physics_oru_recovers_short_parabolic_gap():
    from soccer_analyzer.unified import track_ball_offline

    geometry = _angled_geometry()
    geometry.field_length_m = 40.0
    geometry.field_width_m = 20.0

    # Parabolic airborne trajectory with a 5-frame (0.20 s) occlusion gap in the middle
    g = 9.81
    ball_rows = []
    true_xyz = {}
    for f in range(25):
        t = f / 25.0
        bx = 10.0 + 12.0 * t
        by = 10.0
        bz = max(0.0, 0.5 + 5.5 * t - 0.5 * g * t * t)
        true_xyz[f] = np.array([bx, by, bz])
        if 10 <= f <= 14:
            ball_rows.append({"timestamp_s": t, "observations": []})
        else:
            obs = []
            for cam in ("cam1", "cam2"):
                u, v = geometry.reproject_point(cam, (bx, by, bz * geometry.z_height_sign))
                obs.append({"camera_id": cam, "pixel_xy": [float(u), float(v)], "confidence": 0.95})
            ball_rows.append({"timestamp_s": t, "observations": obs, "stereo_seed": [bx, by, bz]})

    merged = track_ball_offline(geometry, ball_rows, enable_ball_oru=True)
    oru_count = sum(1 for r in merged if r.get("offline", {}).get("source") == "ball_oru_3d")
    assert oru_count >= 4
    for f in range(10, 15):
        est = np.asarray(merged[f]["offline"]["smoothed_x"][:3])
        assert np.linalg.norm(est - true_xyz[f]) < 0.25



