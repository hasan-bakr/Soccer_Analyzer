"""FIFA Semi-Automated 3D Offside (SAOT) engine triggered at exact forward-pass release frames."""

from __future__ import annotations

from ..match_pipeline.schema import BallFrame, MatchEvent, OffsideCheck, PitchGeometry, PlayerTrack
from .teams import canonical_team, infer_team_attack_directions


def _player_xy_at_frame(track: PlayerTrack, frame_idx: int) -> tuple[float, float] | None:
    """Binary-search exact or nearest (±1 frame) player XY at ``frame_idx``."""
    frames = track.frames
    if not frames:
        return None
    lo, hi = 0, len(frames) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        f = int(frames[mid][0])
        if f == frame_idx:
            return float(frames[mid][2]), float(frames[mid][3])
        if f < frame_idx:
            lo = mid + 1
        else:
            hi = mid - 1
    # Allow ±1 frame tolerance
    for cand in (lo, hi):
        if 0 <= cand < len(frames) and abs(int(frames[cand][0]) - frame_idx) <= 1:
            return float(frames[cand][2]), float(frames[cand][3])
    return None


def evaluate_offside_at_frame(
    *,
    check_id: int,
    pass_event_id: int,
    frame_idx: int,
    timestamp_s: float,
    attacking_team: str,
    attack_dir: int,
    passer_id: int,
    receiver_id: int,
    ball_x: float,
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
    attack_dirs: dict[str, int],
    tolerance_m: float = 0.10,
) -> OffsideCheck | None:
    """Evaluate FIFA offside law at exact kick frame ``frame_idx``.

    Effective offside line (for ``attack_dir == +1``):
        ``X_line = max(X_second_last_defender, X_ball, X_halfway)``
    (and ``min(...)`` for ``attack_dir == -1``).
    A receiver is offside iff ``(X_receiver - X_line) * attack_dir > tolerance_m``.
    """
    rec_track = players.get(receiver_id)
    if rec_track is None:
        return None
    rec_xy = _player_xy_at_frame(rec_track, frame_idx)
    if rec_xy is None:
        return None

    defenders: list[tuple[float, int]] = []
    attackers: list[tuple[float, int]] = []
    for gid, tr in players.items():
        xy = _player_xy_at_frame(tr, frame_idx)
        if xy is None:
            continue
        team = canonical_team(tr.team_id, attack_dirs)
        if team == attacking_team:
            attackers.append((xy[0], gid))
        elif team in ("team_a", "team_b"):
            defenders.append((xy[0], gid))

    if not defenders:
        return None

    # Sort defenders from closest-to-own-goal inward:
    # attack_dir == +1 -> defending right goal (max X is closest to goal line) -> sort descending
    # attack_dir == -1 -> defending left goal (min X is closest to goal line) -> sort ascending
    defenders.sort(key=lambda item: item[0], reverse=(attack_dir == 1))
    second_idx = 1 if len(defenders) >= 2 else 0
    def2_x, def2_id = defenders[second_idx]

    if attack_dir == 1:
        offside_line_x = max(def2_x, ball_x, pitch.halfway_x)
    else:
        offside_line_x = min(def2_x, ball_x, pitch.halfway_x)

    receiver_x = rec_xy[0]
    margin_m = (receiver_x - offside_line_x) * attack_dir
    is_offside = margin_m > tolerance_m

    evaluated = []
    for ax, gid in attackers:
        if gid == passer_id:
            continue
        m = (ax - offside_line_x) * attack_dir
        evaluated.append({
            "player_id": gid,
            "x": round(ax, 3),
            "margin_m": round(m, 3),
            "is_offside": m > tolerance_m,
            "is_receiver": gid == receiver_id,
        })

    return OffsideCheck(
        check_id=check_id,
        pass_event_id=pass_event_id,
        frame_idx=frame_idx,
        timestamp_s=timestamp_s,
        attacking_team=attacking_team,
        attack_dir=attack_dir,
        passer_id=passer_id,
        receiver_id=receiver_id,
        ball_x=round(ball_x, 3),
        second_last_defender_id=def2_id,
        second_last_defender_x=round(def2_x, 3),
        offside_line_x=round(offside_line_x, 3),
        receiver_x=round(receiver_x, 3),
        margin_m=round(margin_m, 3),
        is_offside=is_offside,
        players_evaluated=evaluated,
    )


def detect_offside_checks(
    events: list[MatchEvent],
    ball: list[BallFrame],
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
    *,
    attack_dirs: dict[str, int] | None = None,
    min_forward_m: float = 1.5,
    tolerance_m: float = 0.10,
) -> list[OffsideCheck]:
    """Run SAOT offside checks on every forward pass event at its exact release frame."""
    dirs = attack_dirs or infer_team_attack_directions(players, pitch)
    ball_by_frame = {b.frame_idx: b for b in ball if b.tracked}
    checks: list[OffsideCheck] = []
    next_id = 1

    for ev in events:
        if ev.event_type != "pass" or ev.target_player_id is None:
            continue
        if ev.team_id not in ("team_a", "team_b"):
            continue
        atk_dir = dirs.get(ev.team_id, 1)
        forward_m = float(ev.metadata.get("forward_m", 0.0))
        if forward_m < min_forward_m:
            continue

        bf = ball_by_frame.get(ev.frame_idx)
        ball_x = float(bf.x) if bf is not None and bf.x is not None else float(ev.start_xyz[0])
        chk = evaluate_offside_at_frame(
            check_id=next_id,
            pass_event_id=ev.event_id,
            frame_idx=ev.frame_idx,
            timestamp_s=ev.timestamp_s,
            attacking_team=ev.team_id,
            attack_dir=atk_dir,
            passer_id=ev.player_id,
            receiver_id=ev.target_player_id,
            ball_x=ball_x,
            players=players,
            pitch=pitch,
            attack_dirs=dirs,
            tolerance_m=tolerance_m,
        )
        if chk is not None:
            checks.append(chk)
            next_id += 1
    return checks
