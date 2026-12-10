"""3D physics-first event detection: touches, passes, turnovers, shots (km/h), and 3D goals."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..match_pipeline.schema import BallFrame, GoalPlane, MatchEvent, PitchGeometry, PlayerTrack
from .teams import canonical_team, infer_team_attack_directions


@dataclass(frozen=True)
class EventConfig:
    touch_dist_m: float = 1.25
    touch_air_dist_m: float = 0.85
    touch_max_z_m: float = 1.65
    touch_dv_mps: float = 2.5
    touch_angle_deg: float = 25.0
    carry_dist_m: float = 0.95
    carry_min_s: float = 0.20
    touch_debounce_s: float = 0.20

    pass_min_dt_s: float = 0.15
    pass_max_dt_s: float = 3.2
    pass_min_dist_m: float = 2.2
    pass_min_speed_mps: float = 3.5  # ~12.6 km/h minimum average pass speed

    shot_max_range_m: float = 999.0  # No artificial range cap (full-pitch shots allowed)
    shot_min_vx_mps: float = 3.5
    shot_min_speed_mps: float = 7.0
    shot_box_dist_m: float = 9.0
    shot_box_min_speed_mps: float = 5.0
    shot_corridor_margin_m: float = 2.0
    shot_window_frames: int = 14  # ~0.56 s at 25 fps (captures full post-kick velocity peak)

    goal_z_margin_m: float = 0.15
    goal_y_margin_m: float = 0.15
    goal_cooldown_s: float = 10.0


def _index_players_by_frame(
    players: dict[int, PlayerTrack],
) -> dict[int, list[tuple[int, float, float, float, float]]]:
    by_frame: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for gid, tr in players.items():
        for row in tr.frames:
            fidx = int(row[0])
            by_frame.setdefault(fidx, []).append(
                (gid, float(row[2]), float(row[3]), float(row[4]), float(row[5]))
            )
    return by_frame


def _ball_vel(b: BallFrame) -> np.ndarray:
    return np.array([
        float(b.vx or 0.0),
        float(b.vy or 0.0),
        float(b.vz or 0.0),
    ], dtype=float)


def _ball_xyz(b: BallFrame) -> tuple[float, float, float]:
    return (float(b.x or 0.0), float(b.y or 0.0), float(b.z or 0.0))


def _angle_between_2d(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.hypot(v1[0], v1[1]))
    n2 = float(np.hypot(v2[0], v2[1]))
    if n1 < 0.8 or n2 < 0.8:
        return 0.0
    cos_a = float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def detect_goal_crossings(
    ball: list[BallFrame],
    pitch: PitchGeometry,
    *,
    cfg: EventConfig = EventConfig(),
) -> list[dict]:
    """Detect exact 3D ball crossings of the calibrated left/right goal mouth planes."""
    crossings: list[dict] = []
    last_goal_t = -1e9
    tracked = [b for b in ball if b.tracked]
    for i in range(len(tracked) - 1):
        b0, b1 = tracked[i], tracked[i + 1]
        if b1.timestamp_s - b0.timestamp_s > 0.6:
            continue
        if b1.timestamp_s - last_goal_t < cfg.goal_cooldown_s:
            continue

        p0 = np.array([b0.x, b0.y, b0.z], dtype=float)
        p1 = np.array([b1.x, b1.y, b1.z], dtype=float)
        for goal in (pitch.left_goal, pitch.right_goal):
            # Signed distance to goal plane (+ means into the net, - means on the pitch)
            s0 = (p0[0] - goal.x_mean) * goal.outward_x_sign
            s1 = (p1[0] - goal.x_mean) * goal.outward_x_sign
            if s0 <= 0.0 and s1 > 0.0 and (s1 - s0) > 1e-6:
                alpha = -s0 / (s1 - s0)
                hit = p0 + alpha * (p1 - p0)
                y_hit, z_hit = float(hit[1]), float(hit[2])
                in_y = (goal.y_min - cfg.goal_y_margin_m) <= y_hit <= (goal.y_max + cfg.goal_y_margin_m)
                in_z = -0.15 <= z_hit <= (goal.z_max + cfg.goal_z_margin_m)
                if in_y and in_z:
                    crossings.append({
                        "frame_idx": b1.frame_idx,
                        "timestamp_s": b1.timestamp_s,
                        "goal_side": goal.side,
                        "hit_xyz": (float(hit[0]), y_hit, max(0.0, z_hit)),
                        "is_goal": True,
                    })
                    last_goal_t = b1.timestamp_s
                    break
                elif in_y and z_hit > (goal.z_max + cfg.goal_z_margin_m):
                    crossings.append({
                        "frame_idx": b1.frame_idx,
                        "timestamp_s": b1.timestamp_s,
                        "goal_side": goal.side,
                        "hit_xyz": (float(hit[0]), y_hit, z_hit),
                        "is_goal": False,
                        "reason": "over_crossbar",
                    })
    return crossings


def detect_touches(
    ball: list[BallFrame],
    players: dict[int, PlayerTrack],
    attack_dirs: dict[str, int],
    *,
    cfg: EventConfig = EventConfig(),
) -> list[dict]:
    """Detect player-ball touches using 3D proximity + kinematic impulse or sustained carry."""
    players_by_frame = _index_players_by_frame(players)
    ball_by_idx = {b.frame_idx: i for i, b in enumerate(ball)}
    touches: list[dict] = []
    last_touch_t_by_player: dict[int, float] = {}
    carry_start: dict[int, float] = {}

    for i, bf in enumerate(ball):
        if not bf.tracked or (bf.z is not None and bf.z > cfg.touch_max_z_m):
            carry_start.clear()
            continue
        cands = players_by_frame.get(bf.frame_idx)
        if not cands:
            continue

        # Nearest player in XY
        best_gid = -1
        best_dist = 1e9
        for gid, px, py, _pvx, _pvy in cands:
            d = math.hypot(float(bf.x) - px, float(bf.y) - py)
            if d < best_dist:
                best_dist = d
                best_gid = gid

        max_d = cfg.touch_air_dist_m if (bf.z is not None and bf.z > 0.60) else cfg.touch_dist_m
        if best_gid < 0 or best_dist > max_d:
            carry_start.clear()
            continue

        # Compute LOCAL kinematic impulse around frame i (±2 frames = ±0.08 s) so a ball
        # merely flying past a defender 2-3 frames after a teammate's kick does not steal
        # the kicker's impulse via an overly wide ±4 frame window.
        i_prev = max(0, i - 2)
        i_next = min(len(ball) - 1, i + 2)
        b_prev = ball[i_prev] if ball[i_prev].tracked else bf
        b_next = ball[i_next] if ball[i_next].tracked else bf
        v_prev = _ball_vel(b_prev)
        v_next = _ball_vel(b_next)
        dv = float(np.linalg.norm(v_next - v_prev))
        dtheta = _angle_between_2d(v_prev, v_next)

        is_impulse = (dv >= cfg.touch_dv_mps) or (dtheta >= cfg.touch_angle_deg)
        is_carry = False
        if best_dist <= cfg.carry_dist_m:
            t0 = carry_start.setdefault(best_gid, bf.timestamp_s)
            if bf.timestamp_s - t0 >= cfg.carry_min_s:
                is_carry = True
        else:
            carry_start.pop(best_gid, None)

        if not (is_impulse or is_carry):
            continue

        prev_t = last_touch_t_by_player.get(best_gid, -1e9)
        if bf.timestamp_s - prev_t < cfg.touch_debounce_s:
            continue

        # Prevent a defender who the ball merely flies past 1-3 frames after a kick from
        # stealing the kicker's impulse (unless the ball genuinely deflects or re-accelerates).
        if touches and touches[-1]["player_id"] != best_gid:
            dt_prev_any = bf.timestamp_s - touches[-1]["timestamp_s"]
            if dt_prev_any < 0.16:
                v_cur = _ball_vel(bf)
                v_fwd = _ball_vel(ball[min(len(ball) - 1, i + 2)])
                fwd_ang = _angle_between_2d(v_cur, v_fwd)
                fwd_accel = float(np.linalg.norm(v_fwd)) - float(np.linalg.norm(v_cur))
                if fwd_ang < cfg.touch_angle_deg and fwd_accel < cfg.touch_dv_mps:
                    continue

        last_touch_t_by_player[best_gid] = bf.timestamp_s
        carry_start.pop(best_gid, None)
        tr = players[best_gid]
        touches.append({
            "frame_idx": bf.frame_idx,
            "ball_list_idx": i,
            "timestamp_s": bf.timestamp_s,
            "player_id": best_gid,
            "team_id": canonical_team(tr.team_id, attack_dirs),
            "is_goalkeeper": tr.is_goalkeeper,
            "xyz": _ball_xyz(bf),
            "dv_mps": dv,
            "dtheta_deg": dtheta,
            "dist_m": best_dist,
        })
    return touches


def _post_touch_peak_velocity(
    ball: list[BallFrame],
    ball_idx: int,
    window: int,
    *,
    max_ball_idx: int | None = None,
) -> tuple[float, np.ndarray, float]:
    """Return ``(peak_speed_mps, velocity_vec_at_peak, max_z_m)`` in the post-touch window."""
    end = min(len(ball), ball_idx + window + 1)
    if max_ball_idx is not None:
        end = min(end, max_ball_idx)
    peak_speed = 0.0
    peak_vec = np.zeros(3, dtype=float)
    max_z = 0.0
    for k in range(ball_idx, end):
        bf = ball[k]
        if not bf.tracked:
            continue
        v = _ball_vel(bf)
        spd = float(np.linalg.norm(v))
        max_z = max(max_z, float(bf.z or 0.0))
        if spd > peak_speed:
            peak_speed = spd
            peak_vec = v
    return peak_speed, peak_vec, max_z


def _projected_y_at_goal(
    start_xyz: tuple[float, float, float],
    vel: np.ndarray,
    goal: GoalPlane,
) -> float | None:
    vx = float(vel[0])
    dx = goal.x_mean - start_xyz[0]
    if vx * dx <= 1e-3:
        return None
    t_hit = dx / vx
    if t_hit <= 0.0 or t_hit > 4.0:
        return None
    return float(start_xyz[1] + vel[1] * t_hit)


def detect_events(
    ball: list[BallFrame],
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
    *,
    attack_dirs: dict[str, int] | None = None,
    cfg: EventConfig = EventConfig(),
) -> list[MatchEvent]:
    """Detect touches, passes, turnovers, 4-stage shots (km/h), and calibrated 3D goals."""
    dirs = attack_dirs or infer_team_attack_directions(players, pitch)
    touches = detect_touches(ball, players, dirs, cfg=cfg)
    crossings = detect_goal_crossings(ball, pitch, cfg=cfg)

    events: list[MatchEvent] = []
    next_id = 1

    def _add(**kwargs) -> MatchEvent:
        nonlocal next_id
        ev = MatchEvent(event_id=next_id, **kwargs)
        next_id += 1
        events.append(ev)
        return ev

    # Emit touch events first (kept in sequence)
    for t in touches:
        _add(
            event_type="touch",
            frame_idx=t["frame_idx"],
            timestamp_s=t["timestamp_s"],
            team_id=t["team_id"],
            player_id=t["player_id"],
            start_xyz=t["xyz"],
            end_xyz=t["xyz"],
            metadata={"dv_mps": round(t["dv_mps"], 2), "dtheta_deg": round(t["dtheta_deg"], 1)},
        )

    # Track which goal crossings were matched to a shot
    used_crossings: set[int] = set()

    for idx, t0 in enumerate(touches):
        team0 = t0["team_id"]
        if team0 not in ("team_a", "team_b"):
            continue
        atk_dir = dirs.get(team0, 1)
        opp_goal = pitch.right_goal if atk_dir == 1 else pitch.left_goal

        p0 = t0["xyz"]
        dist_to_goal = math.hypot(opp_goal.x_mean - p0[0], opp_goal.y_center - p0[1])
        t_next = touches[idx + 1] if idx + 1 < len(touches) else None

        # If the same player touches the ball again shortly after (control/carry -> kick),
        # defer shot/pass evaluation to the actual release touch `t_next`.
        if (
            t_next is not None
            and t_next["player_id"] == t0["player_id"]
            and (t_next["timestamp_s"] - t0["timestamp_s"]) <= 0.65
        ):
            continue

        next_b_idx = t_next["ball_list_idx"] if t_next is not None else None
        peak_speed, peak_vel, max_z = _post_touch_peak_velocity(
            ball, t0["ball_list_idx"], cfg.shot_window_frames, max_ball_idx=next_b_idx,
        )

        # Check if a 3D goal/over-crossbar crossing occurs shortly after this touch
        matched_crossing_idx: int | None = None
        next_t_lim = t_next["timestamp_s"] if t_next is not None else (t0["timestamp_s"] + 3.0)
        for ci, cr in enumerate(crossings):
            if ci in used_crossings:
                continue
            if cr["goal_side"] != opp_goal.side:
                continue
            if t0["timestamp_s"] < cr["timestamp_s"] <= min(next_t_lim + 0.15, t0["timestamp_s"] + 3.0):
                matched_crossing_idx = ci
                break

        # 4-stage Shot test
        y_proj = _projected_y_at_goal(p0, peak_vel, opp_goal)
        in_corridor = (
            y_proj is not None
            and (opp_goal.y_min - cfg.shot_corridor_margin_m) <= y_proj <= (opp_goal.y_max + cfg.shot_corridor_margin_m)
        )
        speed_thresh = cfg.shot_box_min_speed_mps if dist_to_goal <= cfg.shot_box_dist_m else cfg.shot_min_speed_mps
        vx_toward = float(peak_vel[0]) * atk_dir

        is_shot_kinematic = (
            dist_to_goal <= cfg.shot_max_range_m
            and vx_toward >= cfg.shot_min_vx_mps
            and peak_speed >= speed_thresh
            and in_corridor
        )

        # Hard-pass filter: if next touch is a teammate far from goal and no goal crossing happened, it's a pass
        if is_shot_kinematic and matched_crossing_idx is None and t_next is not None:
            dt_next = t_next["timestamp_s"] - t0["timestamp_s"]
            if t_next["team_id"] == team0 and t_next["player_id"] != t0["player_id"] and dt_next <= 2.5:
                next_dist_goal = math.hypot(opp_goal.x_mean - t_next["xyz"][0], opp_goal.y_center - t_next["xyz"][1])
                if next_dist_goal > 4.0:
                    is_shot_kinematic = False

        if is_shot_kinematic or matched_crossing_idx is not None:
            outcome = "off_target"
            end_xyz = (opp_goal.x_mean, y_proj if y_proj is not None else opp_goal.y_center, max_z)
            if matched_crossing_idx is not None:
                cr = crossings[matched_crossing_idx]
                used_crossings.add(matched_crossing_idx)
                end_xyz = cr["hit_xyz"]
                outcome = "goal" if cr["is_goal"] else "off_target"
            elif t_next is not None and t_next["team_id"] != team0 and (t_next["timestamp_s"] - t0["timestamp_s"]) <= 2.5:
                end_xyz = t_next["xyz"]
                if t_next["is_goalkeeper"]:
                    outcome = "on_target"
                else:
                    outcome = "blocked"

            shot_ev = _add(
                event_type="shot",
                frame_idx=t0["frame_idx"],
                timestamp_s=t0["timestamp_s"],
                team_id=team0,
                player_id=t0["player_id"],
                start_xyz=p0,
                end_xyz=end_xyz,
                speed_kmh=round(peak_speed * 3.6, 1),
                distance_m=round(dist_to_goal, 2),
                outcome=outcome,
                metadata={"z_max_m": round(max_z, 2), "goal_side": opp_goal.side},
            )
            if outcome == "goal" and matched_crossing_idx is not None:
                cr = crossings[matched_crossing_idx]
                _add(
                    event_type="goal",
                    frame_idx=cr["frame_idx"],
                    timestamp_s=cr["timestamp_s"],
                    team_id=team0,
                    player_id=t0["player_id"],
                    start_xyz=p0,
                    end_xyz=cr["hit_xyz"],
                    speed_kmh=shot_ev.speed_kmh,
                    distance_m=shot_ev.distance_m,
                    outcome="goal",
                    metadata={"shot_event_id": shot_ev.event_id, "goal_side": opp_goal.side},
                )
            continue

        # Pass / Turnover between consecutive touches
        if t_next is None:
            continue
        dt = t_next["timestamp_s"] - t0["timestamp_s"]
        if not (cfg.pass_min_dt_s <= dt <= cfg.pass_max_dt_s):
            continue
        p1 = t_next["xyz"]
        travel = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if travel < cfg.pass_min_dist_m:
            continue
        if (travel / max(dt, 1e-3)) < cfg.pass_min_speed_mps:
            continue
        if t_next["player_id"] == t0["player_id"]:
            continue

        avg_speed_kmh = round((travel / max(dt, 1e-3)) * 3.6, 1)
        if t_next["team_id"] == team0:
            _add(
                event_type="pass",
                frame_idx=t0["frame_idx"],
                timestamp_s=t0["timestamp_s"],
                team_id=team0,
                player_id=t0["player_id"],
                target_player_id=t_next["player_id"],
                start_xyz=p0,
                end_xyz=p1,
                speed_kmh=avg_speed_kmh,
                distance_m=round(travel, 2),
                outcome="completed",
                metadata={
                    "receive_frame_idx": t_next["frame_idx"],
                    "receive_timestamp_s": t_next["timestamp_s"],
                    "forward_m": round((p1[0] - p0[0]) * atk_dir, 2),
                },
            )
        elif t_next["team_id"] in ("team_a", "team_b"):
            _add(
                event_type="turnover",
                frame_idx=t0["frame_idx"],
                timestamp_s=t0["timestamp_s"],
                team_id=team0,
                player_id=t0["player_id"],
                target_player_id=t_next["player_id"],
                start_xyz=p0,
                end_xyz=p1,
                speed_kmh=avg_speed_kmh,
                distance_m=round(travel, 2),
                outcome="intercepted",
                metadata={
                    "interceptor_team": t_next["team_id"],
                    "receive_frame_idx": t_next["frame_idx"],
                },
            )

    # Catch any unattributed 3D goal crossing (e.g. deflection/occlusion at kick)
    for ci, cr in enumerate(crossings):
        if ci in used_crossings or not cr["is_goal"]:
            continue
        scoring_team = "team_a" if (
            (cr["goal_side"] == "right" and dirs.get("team_a", 1) == 1)
            or (cr["goal_side"] == "left" and dirs.get("team_a", 1) == -1)
        ) else "team_b"
        # Link to a recent shot by the scoring team (e.g. goalkeeper/defender deflection into net)
        linked_shot = None
        for ev in reversed(events):
            if ev.event_type == "shot" and ev.team_id == scoring_team:
                if 0.0 <= (cr["timestamp_s"] - ev.timestamp_s) <= 1.5:
                    linked_shot = ev
                    ev.outcome = "goal"
                    break
        _add(
            event_type="goal",
            frame_idx=cr["frame_idx"],
            timestamp_s=cr["timestamp_s"],
            team_id=scoring_team,
            player_id=linked_shot.player_id if linked_shot is not None else -1,
            start_xyz=linked_shot.start_xyz if linked_shot is not None else cr["hit_xyz"],
            end_xyz=cr["hit_xyz"],
            speed_kmh=linked_shot.speed_kmh if linked_shot is not None else 0.0,
            distance_m=linked_shot.distance_m if linked_shot is not None else 0.0,
            outcome="goal",
            metadata={"goal_side": cr["goal_side"], "unattributed": linked_shot is None},
        )

    events.sort(key=lambda e: (e.frame_idx, e.event_id))
    return events
