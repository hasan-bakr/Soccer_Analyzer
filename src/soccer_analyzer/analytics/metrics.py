"""Live per-frame cumulative match metrics, active-play possession, pass network, and player cards."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..match_pipeline.schema import BallFrame, MatchBundle, MatchEvent, OffsideCheck, PitchGeometry, PlayerTrack
from .teams import canonical_team, infer_team_attack_directions


@dataclass(frozen=True)
class MetricsConfig:
    distance_deadband_mps: float = 0.35
    max_player_speed_mps: float = 10.5
    sprint_speed_mps: float = 5.5
    sprint_min_duration_s: float = 0.80
    dead_ball_speed_mps: float = 0.20
    dead_ball_min_s: float = 3.0
    post_goal_dead_s: float = 8.0


def _compute_player_kinematics(
    players: dict[int, PlayerTrack],
    attack_dirs: dict[str, int],
    cfg: MetricsConfig,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, float]], dict[int, dict[str, int]]]:
    """Compute per-player totals and per-frame team incremental distance & sprint events."""
    player_summary: dict[int, dict[str, Any]] = {}
    dist_inc_by_frame: dict[int, dict[str, float]] = defaultdict(lambda: {"team_a": 0.0, "team_b": 0.0})
    sprint_inc_by_frame: dict[int, dict[str, int]] = defaultdict(lambda: {"team_a": 0, "team_b": 0})

    for gid, tr in players.items():
        team = canonical_team(tr.team_id, attack_dirs)
        total_dist = 0.0
        max_spd = 0.0
        sprints = 0
        sprint_start_t: float | None = None
        sprint_counted = False

        frames = tr.frames
        for i in range(len(frames)):
            fidx = int(frames[i][0])
            ts = float(frames[i][1])
            vx, vy = float(frames[i][4]), float(frames[i][5])
            spd = min(math.hypot(vx, vy), cfg.max_player_speed_mps)

            if i > 0:
                dt = float(frames[i][1] - frames[i - 1][1])
                if 0.0 < dt <= 0.5:
                    step_d = math.hypot(frames[i][2] - frames[i - 1][2], frames[i][3] - frames[i - 1][3])
                    step_spd = step_d / dt
                    if step_spd <= cfg.max_player_speed_mps:
                        spd = max(spd, step_spd) if spd < cfg.distance_deadband_mps else spd
                    if step_spd >= cfg.distance_deadband_mps and step_spd <= cfg.max_player_speed_mps:
                        total_dist += step_d
                        if team in ("team_a", "team_b"):
                            dist_inc_by_frame[fidx][team] += step_d

            if spd > max_spd:
                max_spd = spd

            if spd >= cfg.sprint_speed_mps:
                if sprint_start_t is None:
                    sprint_start_t = ts
                    sprint_counted = False
                elif not sprint_counted and (ts - sprint_start_t) >= cfg.sprint_min_duration_s:
                    sprints += 1
                    sprint_counted = True
                    if team in ("team_a", "team_b"):
                        sprint_inc_by_frame[fidx][team] += 1
            else:
                sprint_start_t = None
                sprint_counted = False

        xs = [float(f[2]) for f in frames]
        ys = [float(f[3]) for f in frames]
        player_summary[gid] = {
            "global_id": gid,
            "label": tr.label,
            "jersey_number": tr.jersey_number,
            "team_id": team,
            "is_goalkeeper": tr.is_goalkeeper,
            "distance_m": round(total_dist, 1),
            "max_speed_kmh": round(max_spd * 3.6, 1),
            "sprints": sprints,
            "avg_xy": [round(float(np.mean(xs)), 2), round(float(np.mean(ys)), 2)] if xs else [0.0, 0.0],
            "touches": 0,
            "passes_completed": 0,
            "turnovers": 0,
            "shots": 0,
            "goals": 0,
        }
    return player_summary, dist_inc_by_frame, sprint_inc_by_frame


def compute_match_metrics(
    bundle: MatchBundle,
    pitch: PitchGeometry,
    *,
    attack_dirs: dict[str, int] | None = None,
    cfg: MetricsConfig = MetricsConfig(),
) -> dict[str, Any]:
    """Compute per-frame live broadcast counters (`frame_stats`) and end-of-match summaries."""
    dirs = attack_dirs or infer_team_attack_directions(bundle.players, pitch)
    player_stats, dist_inc, sprint_inc = _compute_player_kinematics(bundle.players, dirs, cfg)

    events_by_frame: dict[int, list[MatchEvent]] = defaultdict(list)
    for ev in bundle.events:
        events_by_frame[ev.frame_idx].append(ev)

    offsides_by_frame: dict[int, list[OffsideCheck]] = defaultdict(list)
    for chk in bundle.offside_checks:
        if chk.is_offside:
            offsides_by_frame[chk.frame_idx].append(chk)

    # Running cumulative counters for the 2x2 Live Broadcast Stats Panel
    score = {"team_a": 0, "team_b": 0}
    passes_ok = {"team_a": 0, "team_b": 0}
    passes_att = {"team_a": 0, "team_b": 0}
    shots = {"team_a": 0, "team_b": 0}
    shots_on = {"team_a": 0, "team_b": 0}
    turnovers = {"team_a": 0, "team_b": 0}
    interceptions = {"team_a": 0, "team_b": 0}
    offsides = {"team_a": 0, "team_b": 0}
    team_dist = {"team_a": 0.0, "team_b": 0.0}
    team_sprints = {"team_a": 0, "team_b": 0}
    top_shot = {
        "team_a": {"speed_kmh": 0.0, "label": "-"},
        "team_b": {"speed_kmh": 0.0, "label": "-"},
    }
    poss_frames = {"team_a": 0, "team_b": 0}
    current_poss: str | None = None
    still_since_t: float | None = None
    post_goal_until_t: float = -1e9
    ticker: list[dict[str, Any]] = []

    pass_edges: dict[str, Counter[tuple[int, int]]] = {"team_a": Counter(), "team_b": Counter()}
    shot_map: list[dict[str, Any]] = []
    frame_stats: dict[int, dict[str, Any]] = {}

    def _label(pid: int) -> str:
        if pid in bundle.players:
            return bundle.players[pid].label
        return f"P{pid}" if pid >= 0 else "?"

    for bf in bundle.ball:
        fidx = bf.frame_idx
        ts = bf.timestamp_s

        # Accumulate team kinematics
        if fidx in dist_inc:
            team_dist["team_a"] += dist_inc[fidx]["team_a"]
            team_dist["team_b"] += dist_inc[fidx]["team_b"]
        if fidx in sprint_inc:
            team_sprints["team_a"] += sprint_inc[fidx]["team_a"]
            team_sprints["team_b"] += sprint_inc[fidx]["team_b"]

        # Process events on this frame
        for ev in events_by_frame.get(fidx, ()):
            t = ev.team_id
            pid = ev.player_id
            if ev.event_type == "touch":
                if t in ("team_a", "team_b"):
                    current_poss = t
                    post_goal_until_t = -1e9
                if pid in player_stats:
                    player_stats[pid]["touches"] += 1
            elif ev.event_type == "pass" and t in ("team_a", "team_b"):
                passes_ok[t] += 1
                passes_att[t] += 1
                if pid in player_stats:
                    player_stats[pid]["passes_completed"] += 1
                if ev.target_player_id is not None:
                    pass_edges[t][(pid, ev.target_player_id)] += 1
                ticker.append({
                    "timestamp_s": round(ts, 1),
                    "type": "PASS",
                    "team_id": t,
                    "text": f"PASS {_label(pid)} -> {_label(ev.target_player_id or -1)} ({ev.distance_m:.1f}m)",
                })
            elif ev.event_type == "turnover" and t in ("team_a", "team_b"):
                passes_att[t] += 1
                turnovers[t] += 1
                if pid in player_stats:
                    player_stats[pid]["turnovers"] += 1
                opp = ev.metadata.get("interceptor_team")
                if opp in ("team_a", "team_b"):
                    interceptions[opp] += 1
            elif ev.event_type == "shot" and t in ("team_a", "team_b"):
                shots[t] += 1
                if ev.outcome in ("goal", "on_target"):
                    shots_on[t] += 1
                if pid in player_stats:
                    player_stats[pid]["shots"] += 1
                if ev.speed_kmh > top_shot[t]["speed_kmh"]:
                    top_shot[t] = {"speed_kmh": ev.speed_kmh, "label": _label(pid)}
                shot_map.append({
                    "event_id": ev.event_id,
                    "frame_idx": fidx,
                    "timestamp_s": round(ts, 2),
                    "team_id": t,
                    "player_id": pid,
                    "label": _label(pid),
                    "start_xyz": list(ev.start_xyz) if ev.start_xyz else None,
                    "end_xyz": list(ev.end_xyz) if ev.end_xyz else None,
                    "speed_kmh": ev.speed_kmh,
                    "outcome": ev.outcome,
                })
                ticker.append({
                    "timestamp_s": round(ts, 1),
                    "type": "SHOT",
                    "team_id": t,
                    "text": f"SHOT {_label(pid)} {ev.speed_kmh:.0f} km/h ({ev.outcome})",
                })
            elif ev.event_type == "goal" and t in ("team_a", "team_b"):
                score[t] += 1
                post_goal_until_t = ts + cfg.post_goal_dead_s
                if pid in player_stats:
                    player_stats[pid]["goals"] += 1
                ticker.append({
                    "timestamp_s": round(ts, 1),
                    "type": "GOAL",
                    "team_id": t,
                    "text": f"GOAL! {_label(pid)} ({ev.speed_kmh:.0f} km/h)",
                })

        for chk in offsides_by_frame.get(fidx, ()):
            if chk.attacking_team in ("team_a", "team_b"):
                offsides[chk.attacking_team] += 1
                ticker.append({
                    "timestamp_s": round(ts, 1),
                    "type": "OFFSIDE",
                    "team_id": chk.attacking_team,
                    "text": f"VAR OFFSIDE {_label(chk.receiver_id)} (+{chk.margin_m:.2f}m)",
                })

        # Active-play possession accounting (exclude stationary dead-ball & post-goal pause)
        is_dead = ts < post_goal_until_t
        if not is_dead:
            if not bf.tracked or bf.speed_mps < cfg.dead_ball_speed_mps:
                if still_since_t is None:
                    still_since_t = ts
                elif (ts - still_since_t) >= cfg.dead_ball_min_s:
                    is_dead = True
            else:
                still_since_t = None

        if not is_dead and current_poss in ("team_a", "team_b"):
            poss_frames[current_poss] += 1

        tot_poss = poss_frames["team_a"] + poss_frames["team_b"]
        poss_pct = (
            {
                "team_a": round(100.0 * poss_frames["team_a"] / tot_poss, 1),
                "team_b": round(100.0 * poss_frames["team_b"] / tot_poss, 1),
            }
            if tot_poss > 0
            else {"team_a": 50.0, "team_b": 50.0}
        )
        pass_acc = {
            k: round(100.0 * passes_ok[k] / passes_att[k], 1) if passes_att[k] > 0 else 0.0
            for k in ("team_a", "team_b")
        }

        frame_stats[fidx] = {
            "frame_idx": fidx,
            "timestamp_s": round(ts, 3),
            "score": dict(score),
            "possession_team": "dead_ball" if is_dead else current_poss,
            "possession_pct": poss_pct,
            "passes_completed": dict(passes_ok),
            "passes_attempted": dict(passes_att),
            "pass_accuracy_pct": pass_acc,
            "shots": dict(shots),
            "shots_on_target": dict(shots_on),
            "turnovers": dict(turnovers),
            "interceptions": dict(interceptions),
            "offsides": dict(offsides),
            "team_distance_m": {k: round(v, 1) for k, v in team_dist.items()},
            "team_sprints": dict(team_sprints),
            "top_shot_kmh": {k: dict(v) for k, v in top_shot.items()},
            "recent_events": list(ticker[-3:]),
        }

    # Build end-of-match Pass Network per team
    pass_network: dict[str, dict[str, Any]] = {}
    for team in ("team_a", "team_b"):
        nodes = [
            {
                "player_id": gid,
                "label": ps["label"],
                "avg_xy": ps["avg_xy"],
                "touches": ps["touches"],
                "is_goalkeeper": ps["is_goalkeeper"],
            }
            for gid, ps in player_stats.items()
            if ps["team_id"] == team
        ]
        edges = [
            {"from": src, "to": dst, "count": int(cnt)}
            for (src, dst), cnt in pass_edges[team].most_common()
        ]
        pass_network[team] = {"nodes": nodes, "edges": edges}

    final_snapshot = frame_stats[bundle.ball[-1].frame_idx] if bundle.ball else {}
    return {
        "attack_directions": dirs,
        "summary": final_snapshot,
        "frame_stats": frame_stats,
        "player_stats": player_stats,
        "pass_network": pass_network,
        "shot_map": shot_map,
    }
