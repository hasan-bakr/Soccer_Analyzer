"""Synthetic tests for Pitch Control, Passing Lanes, Broadcast AR, 2x2 Quad, and Virtual PTZ."""

from pathlib import Path
import numpy as np

from soccer_analyzer.ar import (
    BoardAnimationState,
    FlameParticleSystem,
    compose_broadcast_quad,
    compute_passing_lanes,
    compute_pitch_control_grid,
    draw_broadcast_ar_camera,
    draw_goal_plane_cv_flash,
    draw_pass_kinetic_arc,
    draw_tactical_3d_panel,
    draw_var_offside_overlay,
    grass_mask,
    render_stats_panel,
)
from soccer_analyzer.clips import VirtualPTZCamera, select_best_camera
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.match_pipeline.schema import OffsideCheck, load_pitch_geometry


def test_pitch_control_bounds_and_ownership():
    pitch = load_pitch_geometry(Path("assets/scenes/futsal_final_v1/scene.json"))
    players = [
        {"player_id": 1, "team_id": "team_a", "x": 8.0, "y": 11.5, "vx": 0.0, "vy": 0.0},
        {"player_id": 2, "team_id": "team_b", "x": 34.0, "y": 11.5, "vx": 0.0, "vy": 0.0},
    ]
    grid = compute_pitch_control_grid(players, pitch)
    assert grid.prob_team_a.shape == (24, 42)
    assert float(grid.prob_team_a.min()) >= 0.0
    assert float(grid.prob_team_a.max()) <= 1.0
    # Left side strongly controlled by Team A, right side by Team B
    assert float(grid.prob_team_a[12, 4]) > 0.90
    assert float(grid.prob_team_a[12, -5]) < 0.10


def test_passing_lanes_open_vs_blocked():
    # Carrier #1 at (10, 10) -> open teammate #2 at (20, 10), blocked teammate #3 at (20, 18)
    # Defender #10 stands right in the lane between #1 and #3 at (15, 14)
    players = [
        {"player_id": 1, "team_id": "team_a", "x": 10.0, "y": 10.0, "vx": 0.0, "vy": 0.0},
        {"player_id": 2, "team_id": "team_a", "x": 20.0, "y": 10.0, "vx": 0.0, "vy": 0.0},
        {"player_id": 3, "team_id": "team_a", "x": 20.0, "y": 18.0, "vx": 0.0, "vy": 0.0},
        {"player_id": 10, "team_id": "team_b", "x": 15.0, "y": 14.0, "vx": 0.0, "vy": 0.0},
    ]
    lanes = compute_passing_lanes((10.2, 10.0), players)
    assert len(lanes) == 2
    by_rec = {ln.receiver_id: ln for ln in lanes}
    assert by_rec[2].status == "open"
    assert by_rec[3].status == "blocked"
    assert by_rec[2].risk < by_rec[3].risk


def test_broadcast_ar_var_offside_and_quad_composition():
    geom = CameraGeometry.load(Path("assets/calibration/adjusted/cameras.json"))
    pitch = load_pitch_geometry(Path("assets/scenes/futsal_final_v1/scene.json"))

    # Synthetic green turf 1080p frame
    turf = np.full((2160, 3840, 3), (45, 120, 55), dtype=np.uint8)
    assert float(grass_mask(turf).mean()) > 0.95

    players = [
        {"player_id": 1, "team_id": "team_a", "is_goalkeeper": False, "label": "#5", "jersey_number": "5", "x": 15.0, "y": 11.0, "vx": 2.0, "vy": 0.0, "speed_kmh": 18.0},
        {"player_id": 2, "team_id": "team_a", "is_goalkeeper": False, "label": "#6", "jersey_number": "6", "x": 26.0, "y": 12.0, "vx": 0.0, "vy": 0.0, "speed_kmh": 8.0},
        {"player_id": 10, "team_id": "team_b", "is_goalkeeper": False, "label": "#8", "jersey_number": "8", "x": 24.5, "y": 11.5, "vx": 0.0, "vy": 0.0, "speed_kmh": 5.0},
    ]
    grid = compute_pitch_control_grid(players, pitch)
    lanes = compute_passing_lanes((15.2, 11.0), players)
    chk = OffsideCheck(
        check_id=1, pass_event_id=1, frame_idx=50, timestamp_s=2.0,
        attacking_team="team_a", attack_dir=1, passer_id=1, receiver_id=2,
        ball_x=15.2, second_last_defender_id=10, second_last_defender_x=24.5,
        offside_line_x=24.5, receiver_x=26.0, margin_m=1.5, is_offside=True,
    )

    cam1_ar = draw_broadcast_ar_camera(
        turf, geom, "cam1", players,
        ball_xyz=(20.0, 11.5, 1.4), ball_speed_kmh=76.0,
        ball_trail_xyz=[(15.0, 11.0, 0.0), (17.5, 11.2, 0.9), (20.0, 11.5, 1.4)],
        passing_lanes=lanes, pitch_control=grid, offside_check=chk, pitch=pitch,
    )
    assert cam1_ar.shape == turf.shape
    assert not np.array_equal(cam1_ar, turf)

    tac = draw_tactical_3d_panel(pitch, players, ball_xyz=(20.0, 11.5, 1.4))
    assert tac.shape == (540, 960, 3)

    stat_panel = render_stats_panel({
        "timestamp_s": 84.0,
        "score": {"team_a": 1, "team_b": 0},
        "possession_team": "team_a",
        "possession_pct": {"team_a": 54.0, "team_b": 46.0},
        "passes_completed": {"team_a": 18, "team_b": 14},
        "pass_accuracy_pct": {"team_a": 83.0, "team_b": 79.0},
        "shots": {"team_a": 3, "team_b": 2},
        "shots_on_target": {"team_a": 2, "team_b": 1},
        "turnovers": {"team_a": 4, "team_b": 6},
        "interceptions": {"team_a": 6, "team_b": 4},
        "offsides": {"team_a": 1, "team_b": 0},
        "team_distance_m": {"team_a": 1420.0, "team_b": 1380.0},
        "team_sprints": {"team_a": 8, "team_b": 7},
        "top_shot_kmh": {"team_a": {"speed_kmh": 84.0, "label": "#6"}, "team_b": {"speed_kmh": 72.0, "label": "#8"}},
        "recent_events": [{"timestamp_s": 82.0, "team_id": "team_a", "text": "SHOT #6 84 km/h (goal)"}],
    })
    assert stat_panel.shape == (540, 960, 3)

    quad = compose_broadcast_quad(cam1_ar, turf, tac, stat_panel)
    assert quad.shape == (1080, 1920, 3)


def test_virtual_ptz_bounds_and_best_camera():
    geom = CameraGeometry.load(Path("assets/calibration/adjusted/cameras.json"))
    cam_left = select_best_camera(geom, (2.0, 11.5, 0.0))
    cam_right = select_best_camera(geom, (40.0, 11.5, 0.0))
    assert cam_left in ("cam1", "cam2")
    assert cam_right in ("cam1", "cam2")
    assert cam_left != cam_right

    ptz = VirtualPTZCamera(src_size=(3840, 2160), out_size=(1920, 1080), zoom=1.8)
    # Test extreme corner targets stay strictly inside 3840x2160
    for target in ((0.0, 0.0), (3840.0, 2160.0), (1920.0, 1080.0)):
        x1, y1, x2, y2 = ptz.crop_rect(target)
        assert 0 <= x1 < x2 <= 3840
        assert 0 <= y1 < y2 <= 2160
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    out = ptz.render_frame(frame, (1920.0, 1080.0), badge_text="SHOT 84 km/h")
    assert out.shape == (1080, 1920, 3)


def test_vfx_flame_goal_flash_pass_arc_and_kinetic_stats_board():
    geom = CameraGeometry.load(Path("assets/calibration/adjusted/cameras.json"))
    pitch = load_pitch_geometry(Path("assets/scenes/futsal_final_v1/scene.json"))
    bg = np.full((540, 960, 3), (35, 90, 45), dtype=np.uint8)

    flames = FlameParticleSystem(seed=7)
    lit = flames.step_and_draw(bg, (480.0, 270.0), [(420.0, 280.0), (450.0, 275.0), (480.0, 270.0)], intensity=0.95)
    assert lit.shape == bg.shape
    assert float(lit.mean()) > float(bg.mean())

    flashed = draw_goal_plane_cv_flash(
        bg, geom, "cam1", pitch.right_goal, (42.1, 11.2, 0.4), 64.1, progress=0.45, coord_scale=0.25
    )
    assert flashed.shape == bg.shape

    arced = draw_pass_kinetic_arc(
        bg, geom, "cam1", (20.0, 10.0), (28.0, 12.0), 8.2, "team_a", progress=0.25, coord_scale=0.25
    )
    assert arced.shape == bg.shape

    anim = BoardAnimationState(fps=25.0)
    st0 = {
        "frame_idx": 730, "timestamp_s": 29.2,
        "score": {"team_a": 0, "team_b": 0},
        "possession_team": "team_a",
        "possession_pct": {"team_a": 56.0, "team_b": 44.0},
        "passes_completed": {"team_a": 10, "team_b": 5},
        "pass_accuracy_pct": {"team_a": 80.0, "team_b": 60.0},
        "shots": {"team_a": 0, "team_b": 1},
        "shots_on_target": {"team_a": 0, "team_b": 0},
        "turnovers": {"team_a": 2, "team_b": 4},
        "interceptions": {"team_a": 4, "team_b": 2},
        "offsides": {"team_a": 0, "team_b": 1},
        "team_distance_m": {"team_a": 900.0, "team_b": 1000.0},
        "team_sprints": {"team_a": 1, "team_b": 0},
        "top_shot_kmh": {"team_a": {"speed_kmh": 0.0, "label": "-"}, "team_b": {"speed_kmh": 54.1, "label": "#1"}},
        "recent_events": [],
    }
    anim.step(st0)
    st1 = dict(st0)
    st1["frame_idx"] = 742
    st1["timestamp_s"] = 29.68
    st1["score"] = {"team_a": 1, "team_b": 0}
    st1["passes_completed"] = {"team_a": 11, "team_b": 5}
    st1["shots"] = {"team_a": 1, "team_b": 1}
    st1["top_shot_kmh"] = {"team_a": {"speed_kmh": 64.1, "label": "#3"}, "team_b": {"speed_kmh": 54.1, "label": "#1"}}
    anim.step(st1, goal_event={"team_id": "team_a", "scorer": "#3", "speed_kmh": 64.1, "hit_xyz": (42.12, 10.12, 0.0)})
    assert anim.goal_banner_t > 2.5
    assert anim.shot_strike_t["team_a"] > 1.4
    assert anim.delta_t["pass_team_a"] > 0.6

    panel = render_stats_panel(st1, anim_state=anim)
    assert panel.shape == (540, 960, 3)

