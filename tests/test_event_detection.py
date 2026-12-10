"""Synthetic tests for 3D touch, pass, turnover, 4-stage shot, 3D goal vs over-crossbar, and live metrics."""

import math
import numpy as np

from soccer_analyzer.analytics.events import detect_events, detect_goal_crossings
from soccer_analyzer.analytics.metrics import compute_match_metrics
from soccer_analyzer.match_pipeline.schema import (
    BallFrame,
    GoalPlane,
    MatchBundle,
    PitchGeometry,
    PlayerTrack,
)


def _pitch() -> PitchGeometry:
    return PitchGeometry(
        x_bounds=(0.0, 42.2),
        y_bounds=(0.0, 23.3),
        wall_x_bounds=(-1.6, 43.3),
        wall_y_bounds=(-0.9, 24.4),
        halfway_x=21.1,
        left_penalty_x_max=7.0,
        right_penalty_x_min=35.2,
        penalty_y_bounds=(5.8, 17.6),
        left_goal=GoalPlane("left", 0.1, 9.5, 14.0, 2.15, -1.0),
        right_goal=GoalPlane("right", 42.1, 9.5, 14.0, 2.12, 1.0),
    )


def _static_player(gid: int, team: str, x: float, y: float, n_frames: int, *, is_gk: bool = False) -> PlayerTrack:
    return PlayerTrack(
        global_id=gid,
        team_id=team,
        is_goalkeeper=is_gk,
        label=f"#{gid}",
        jersey_number=str(gid),
        frames=[[float(f), f / 25.0, x, y, 0.0, 0.0] for f in range(n_frames)],
    )


def _ball_from_xyz(xyz_list: list[tuple[float, float, float]], fps: float = 25.0) -> list[BallFrame]:
    dt = 1.0 / fps
    out: list[BallFrame] = []
    n = len(xyz_list)
    for f, (x, y, z) in enumerate(xyz_list):
        if f == 0:
            vx, vy, vz = (xyz_list[1][0] - x) / dt, (xyz_list[1][1] - y) / dt, (xyz_list[1][2] - z) / dt
        elif f == n - 1:
            vx, vy, vz = (x - xyz_list[f - 1][0]) / dt, (y - xyz_list[f - 1][1]) / dt, (z - xyz_list[f - 1][2]) / dt
        else:
            vx = (xyz_list[f + 1][0] - xyz_list[f - 1][0]) / (2 * dt)
            vy = (xyz_list[f + 1][1] - xyz_list[f - 1][1]) / (2 * dt)
            vz = (xyz_list[f + 1][2] - xyz_list[f - 1][2]) / (2 * dt)
        spd = math.sqrt(vx * vx + vy * vy + vz * vz)
        out.append(BallFrame(
            frame_idx=f,
            timestamp_s=f * dt,
            x=x, y=y, z=z,
            vx=vx, vy=vy, vz=vz,
            mode="airborne" if z > 0.25 else "ground",
            speed_mps=spd,
        ))
    return out


def test_3d_goal_vs_over_crossbar():
    pitch = _pitch()
    # Trajectory 1: enters right goal at Z = 1.10 m (below crossbar 2.12 m) -> GOAL
    b_goal = _ball_from_xyz([(39.0 + 0.6 * k, 11.5, 1.10) for k in range(10)])
    c_goal = detect_goal_crossings(b_goal, pitch)
    assert len(c_goal) == 1
    assert c_goal[0]["is_goal"] is True
    assert c_goal[0]["goal_side"] == "right"

    # Trajectory 2: crosses right goal line at Z = 2.75 m (over crossbar!) -> NOT a goal
    b_over = _ball_from_xyz([(39.0 + 0.6 * k, 11.5, 2.75) for k in range(10)])
    c_over = detect_goal_crossings(b_over, pitch)
    assert len(c_over) == 1
    assert c_over[0]["is_goal"] is False
    assert c_over[0]["reason"] == "over_crossbar"


def test_pass_shot_goal_and_live_metrics():
    pitch = _pitch()
    # Team A attacks +X (right goal at X=42.1)
    # Sequence (25 fps, 100 frames = 4.0 s):
    # - f 0..19: Ball stationary at A1 (20, 10)
    # - f 20..40: Pass from A1 (20, 10) -> A2 (32, 11.5) (12 m in 0.8s = 15 m/s)
    # - f 41..46: A2 controls at (32, 11.5)
    # - f 47..65: A2 shoots into right goal (32 -> 43.4, y=11.5, z=1.0) at 15 m/s (~54 km/h) -> GOAL!
    # - f 66..99: Ball sits in net (43.4, 11.5, 0.0)
    xyz = []
    for f in range(100):
        if f < 20:
            xyz.append((20.0, 10.0, 0.0))
        elif f <= 40:
            a = (f - 20) / 20.0
            xyz.append((20.0 + 12.0 * a, 10.0 + 1.5 * a, 0.0))
        elif f <= 46:
            xyz.append((32.0, 11.5, 0.0))
        elif f <= 65:
            a = (f - 46) / 19.0
            xyz.append((32.0 + 11.4 * a, 11.5, 1.0 * math.sin(math.pi * a)))
        else:
            xyz.append((43.4, 11.5, 0.0))

    ball = _ball_from_xyz(xyz)
    players = {
        1: _static_player(1, "team_a", 20.0, 10.0, 100),
        2: _static_player(2, "team_a", 32.0, 11.5, 100),
        10: _static_player(10, "team_b", 39.0, 18.0, 100),
        11: _static_player(11, "team_b", 41.0, 16.0, 100, is_gk=True),
    }

    events = detect_events(ball, players, pitch, attack_dirs={"team_a": 1, "team_b": -1})
    types = [e.event_type for e in events]
    assert "pass" in types
    assert "shot" in types
    assert "goal" in types

    passes = [e for e in events if e.event_type == "pass"]
    assert passes[0].player_id == 1 and passes[0].target_player_id == 2
    shots = [e for e in events if e.event_type == "shot"]
    assert shots[0].outcome == "goal"
    assert shots[0].speed_kmh >= 40.0

    bundle = MatchBundle(metadata={}, players=players, ball=ball, events=events)
    metrics = compute_match_metrics(bundle, pitch, attack_dirs={"team_a": 1, "team_b": -1})
    assert metrics["summary"]["score"]["team_a"] == 1
    assert metrics["summary"]["score"]["team_b"] == 0
    assert metrics["summary"]["passes_completed"]["team_a"] == 1
    assert metrics["summary"]["shots"]["team_a"] == 1
    assert metrics["summary"]["shots_on_target"]["team_a"] == 1
    assert len(metrics["pass_network"]["team_a"]["edges"]) == 1
    # Before goal (frame 30), live scoreboard must still be 0-0
    assert metrics["frame_stats"][30]["score"]["team_a"] == 0
    assert metrics["frame_stats"][90]["score"]["team_a"] == 1


def test_goalkeeper_save_classified_as_on_target_shot():
    pitch = _pitch()
    # A2 shoots from (33, 11.5) toward right goal -> GK B11 at (41.0, 11.5) stops it and deflects it away!
    xyz = []
    for f in range(60):
        if f < 10:
            xyz.append((33.0, 11.5, 0.0))
        elif f <= 25:
            a = (f - 10) / 15.0
            xyz.append((33.0 + 8.0 * a, 11.5, 0.5))
        else:
            a = (f - 25) / 34.0
            xyz.append((41.0 - 6.0 * a, 11.5 + 5.0 * a, 0.2))
    ball = _ball_from_xyz(xyz)
    players = {
        2: _static_player(2, "team_a", 33.0, 11.5, 60),
        11: _static_player(11, "team_b", 41.0, 11.5, 60, is_gk=True),
    }
    events = detect_events(ball, players, pitch, attack_dirs={"team_a": 1, "team_b": -1})
    shots = [e for e in events if e.event_type == "shot"]
    goals = [e for e in events if e.event_type == "goal"]
    assert len(shots) == 1
    assert shots[0].outcome == "on_target"
    assert len(goals) == 0


def test_long_range_shot_and_pass_past_defender():
    """Full-pitch long-range shot (>24m) is detected, and a pass flying 0.9m past a defender stays a pass."""
    pitch = _pitch()
    # 1) Pass from A1 (20, 8) -> A2 (32, 16) flying 0.9m past defender B10 at (22.3, 10.1) without deflection!
    xyz = []
    for f in range(80):
        if f < 10:
            xyz.append((20.0, 8.0, 0.0))
        elif f <= 35:
            a = (f - 10) / 25.0
            xyz.append((20.0 + 12.0 * a, 8.0 + 8.0 * a, 0.2))
        else:
            xyz.append((32.0, 16.0, 0.0))
    ball = _ball_from_xyz(xyz)
    players = {
        1: _static_player(1, "team_a", 20.0, 8.0, 80),
        2: _static_player(2, "team_a", 32.0, 16.0, 80),
        # Defender standing 0.9m off the pass line ~4 frames after kick
        10: _static_player(10, "team_b", 22.0, 10.2, 80),
    }
    evs = detect_events(ball, players, pitch, attack_dirs={"team_a": 1, "team_b": -1})
    passes = [e for e in evs if e.event_type == "pass"]
    turnovers = [e for e in evs if e.event_type == "turnover"]
    assert len(passes) == 1
    assert passes[0].player_id == 1 and passes[0].target_player_id == 2
    assert len(turnovers) == 0

    # 2) Long-range shot from 29m away (B10 at X=29.0 shooting toward left goal X=0.0 at 20 m/s = 72 km/h)
    xyz_s = []
    for f in range(55):
        if f < 10:
            xyz_s.append((29.0, 11.5, 0.0))
        else:
            x = max(-0.5, 29.0 - (f - 10) * 0.80)
            xyz_s.append((x, 12.5, 2.6))
    ball_s = _ball_from_xyz(xyz_s)
    players_s = {
        10: _static_player(10, "team_b", 29.0, 11.5, 55),
        1: _static_player(1, "team_a", 1.0, 11.5, 55, is_gk=True),
    }
    evs_s = detect_events(ball_s, players_s, pitch, attack_dirs={"team_a": 1, "team_b": -1})
    shots = [e for e in evs_s if e.event_type == "shot"]
    assert len(shots) == 1
    assert shots[0].player_id == 10
    assert shots[0].speed_kmh >= 60.0

