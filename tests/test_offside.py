"""Synthetic tests for FIFA Semi-Automated 3D Offside (SAOT) engine."""

from soccer_analyzer.analytics.offside import detect_offside_checks, evaluate_offside_at_frame
from soccer_analyzer.match_pipeline.schema import (
    BallFrame,
    GoalPlane,
    MatchEvent,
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


def _p(gid: int, team: str, x: float, y: float = 11.0, frame: int = 50) -> PlayerTrack:
    return PlayerTrack(
        global_id=gid,
        team_id=team,
        frames=[[float(frame), frame / 25.0, x, y, 0.0, 0.0]],
    )


def test_saot_clear_offside_and_onside_attacking_right():
    pitch = _pitch()
    dirs = {"team_a": 1, "team_b": -1}
    # Defending Team B: GK at 41.0, 2nd-last defender at 34.0, midfielder at 26.0
    # Ball kicked by passer #1 at X=25.0 to receiver #2 at X=35.4 (+1.4m beyond 2nd-last defender!)
    players = {
        1: _p(1, "team_a", 25.0),
        2: _p(2, "team_a", 35.4),
        10: _p(10, "team_b", 26.0),
        11: _p(11, "team_b", 34.0),
        12: _p(12, "team_b", 41.0),
    }
    chk = evaluate_offside_at_frame(
        check_id=1, pass_event_id=1, frame_idx=50, timestamp_s=2.0,
        attacking_team="team_a", attack_dir=1, passer_id=1, receiver_id=2,
        ball_x=25.0, players=players, pitch=pitch, attack_dirs=dirs,
    )
    assert chk is not None
    assert chk.second_last_defender_id == 11
    assert chk.offside_line_x == 34.0
    assert chk.is_offside is True
    assert abs(chk.margin_m - 1.4) < 1e-3

    # Move receiver #2 back to 33.5 -> ONSIDE (-0.5m)
    players[2] = _p(2, "team_a", 33.5)
    chk2 = evaluate_offside_at_frame(
        check_id=2, pass_event_id=2, frame_idx=50, timestamp_s=2.0,
        attacking_team="team_a", attack_dir=1, passer_id=1, receiver_id=2,
        ball_x=25.0, players=players, pitch=pitch, attack_dirs=dirs,
    )
    assert chk2 is not None
    assert chk2.is_offside is False
    assert abs(chk2.margin_m - (-0.5)) < 1e-3


def test_saot_behind_ball_and_own_half_exemptions():
    pitch = _pitch()
    dirs = {"team_a": 1, "team_b": -1}

    # 1. Behind-the-ball exemption: 2nd-last defender at 34.0, ball at 37.0, receiver at 36.2 -> ONSIDE!
    players = {
        1: _p(1, "team_a", 37.0),
        2: _p(2, "team_a", 36.2),
        11: _p(11, "team_b", 34.0),
        12: _p(12, "team_b", 41.0),
    }
    chk = evaluate_offside_at_frame(
        check_id=1, pass_event_id=1, frame_idx=50, timestamp_s=2.0,
        attacking_team="team_a", attack_dir=1, passer_id=1, receiver_id=2,
        ball_x=37.0, players=players, pitch=pitch, attack_dirs=dirs,
    )
    assert chk is not None
    assert chk.offside_line_x == 37.0
    assert chk.is_offside is False

    # 2. Own-half exemption: all defenders pushed up to 18.0, receiver at 20.5 (< halfway 21.1) -> ONSIDE!
    players_own = {
        1: _p(1, "team_a", 12.0),
        2: _p(2, "team_a", 20.5),
        11: _p(11, "team_b", 18.0),
        12: _p(12, "team_b", 39.0),
    }
    chk_own = evaluate_offside_at_frame(
        check_id=2, pass_event_id=2, frame_idx=50, timestamp_s=2.0,
        attacking_team="team_a", attack_dir=1, passer_id=1, receiver_id=2,
        ball_x=12.0, players=players_own, pitch=pitch, attack_dirs=dirs,
    )
    assert chk_own is not None
    assert chk_own.offside_line_x == pitch.halfway_x
    assert chk_own.is_offside is False


def test_saot_attacking_left_from_pass_events():
    pitch = _pitch()
    dirs = {"team_a": 1, "team_b": -1}
    # Team B attacks -X (left goal at X=0.1). Team A GK at 1.2, 2nd-last defender at 8.0.
    # Team B passer #10 at 15.0 passes forward to #11 at 6.5 -> OFFSIDE by +1.5m!
    players = {
        1: _p(1, "team_a", 1.2),
        2: _p(2, "team_a", 8.0),
        10: _p(10, "team_b", 15.0),
        11: _p(11, "team_b", 6.5),
    }
    ball = [BallFrame(frame_idx=50, timestamp_s=2.0, x=15.0, y=11.0, z=0.0, vx=-10.0, vy=0.0, vz=0.0, mode="ground", speed_mps=10.0)]
    ev = MatchEvent(
        event_id=1,
        event_type="pass",
        frame_idx=50,
        timestamp_s=2.0,
        team_id="team_b",
        player_id=10,
        target_player_id=11,
        start_xyz=(15.0, 11.0, 0.0),
        end_xyz=(6.5, 11.0, 0.0),
        outcome="completed",
        metadata={"forward_m": 8.5},
    )
    checks = detect_offside_checks([ev], ball, players, pitch, attack_dirs=dirs)
    assert len(checks) == 1
    assert checks[0].is_offside is True
    assert checks[0].second_last_defender_id == 2
    assert abs(checks[0].margin_m - 1.5) < 1e-3
