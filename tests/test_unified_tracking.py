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
