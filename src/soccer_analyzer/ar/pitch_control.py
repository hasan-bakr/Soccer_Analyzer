"""Vectorized velocity-aware 2D Pitch Control and live passing-lane risk estimation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from ..match_pipeline.schema import PitchGeometry


@dataclass(frozen=True)
class PitchControlGrid:
    xs: np.ndarray  # (nx,)
    ys: np.ndarray  # (ny,)
    prob_team_a: np.ndarray  # (ny, nx) in [0, 1]


@dataclass(frozen=True)
class PassingLane:
    passer_id: int
    receiver_id: int
    team_id: str
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    distance_m: float
    risk: float  # 0.0 (wide open) .. 1.0 (blocked)
    status: str  # "open", "tight", "blocked"


def compute_pitch_control_grid(
    players_frame: list[dict],
    pitch: PitchGeometry,
    *,
    nx: int = 42,
    ny: int = 24,
    reaction_s: float = 0.45,
    max_speed_mps: float = 6.5,
    sigma_s: float = 0.55,
) -> PitchControlGrid:
    """Compute Spearman-style velocity-aware Pitch Control probability ``P(team_a)`` over the pitch.

    Each entry in ``players_frame`` has keys ``team_id`` (``team_a`` / ``team_b``), ``x``, ``y``,
    ``vx``, ``vy``.
    """
    xs = np.linspace(pitch.x_bounds[0], pitch.x_bounds[1], nx, dtype=float)
    ys = np.linspace(pitch.y_bounds[0], pitch.y_bounds[1], ny, dtype=float)
    gx, gy = np.meshgrid(xs, ys)  # (ny, nx)

    team_a = [p for p in players_frame if p.get("team_id") == "team_a"]
    team_b = [p for p in players_frame if p.get("team_id") == "team_b"]
    if not team_a and not team_b:
        return PitchControlGrid(xs=xs, ys=ys, prob_team_a=np.full((ny, nx), 0.5, dtype=float))

    def _min_tti(group: list[dict]) -> np.ndarray:
        if not group:
            return np.full((ny, nx), 1e3, dtype=float)
        best = np.full((ny, nx), 1e3, dtype=float)
        for p in group:
            px = float(p["x"]) + float(p.get("vx", 0.0)) * reaction_s
            py = float(p["y"]) + float(p.get("vy", 0.0)) * reaction_s
            d = np.hypot(gx - px, gy - py)
            tti = reaction_s + d / max_speed_mps
            np.minimum(best, tti, out=best)
        return best

    tti_a = _min_tti(team_a)
    tti_b = _min_tti(team_b)
    # Logistic competition between earliest arrival time of Team A vs Team B
    diff = np.clip((tti_b - tti_a) / max(sigma_s, 1e-3), -12.0, 12.0)
    prob_a = 1.0 / (1.0 + np.exp(-diff))
    return PitchControlGrid(xs=xs, ys=ys, prob_team_a=prob_a)


def compute_passing_lanes(
    ball_xy: tuple[float, float],
    players_frame: list[dict],
    *,
    carrier_radius_m: float = 2.0,
    min_pass_dist_m: float = 3.0,
    max_pass_dist_m: float = 24.0,
    pass_speed_mps: float = 13.0,
    defender_speed_mps: float = 5.5,
    max_lanes: int = 3,
) -> list[PassingLane]:
    """Find live passing lanes from the ball carrier to teammates and score interception risk."""
    if not players_frame:
        return []

    bx, by = float(ball_xy[0]), float(ball_xy[1])
    carrier = min(
        players_frame,
        key=lambda p: math.hypot(float(p["x"]) - bx, float(p["y"]) - by),
    )
    carrier_dist = math.hypot(float(carrier["x"]) - bx, float(carrier["y"]) - by)
    carrier_team = carrier.get("team_id")
    if carrier_dist > carrier_radius_m or carrier_team not in ("team_a", "team_b"):
        return []

    cx, cy = float(carrier["x"]), float(carrier["y"])
    cid = int(carrier["player_id"])
    opponents = [p for p in players_frame if p.get("team_id") not in (carrier_team, "unknown", None)]
    teammates = [
        p for p in players_frame
        if p.get("team_id") == carrier_team and int(p["player_id"]) != cid
    ]

    lanes: list[PassingLane] = []
    for tm in teammates:
        tx, ty = float(tm["x"]), float(tm["y"])
        dx, dy = tx - cx, ty - cy
        dist = math.hypot(dx, dy)
        if not (min_pass_dist_m <= dist <= max_pass_dist_m):
            continue

        # Sample 7 interior points along the pass segment and test defender interception margin
        max_risk = 0.0
        for s in (0.20, 0.35, 0.50, 0.65, 0.80, 0.92):
            px = cx + s * dx
            py = cy + s * dy
            t_ball = (s * dist) / pass_speed_mps
            for opp in opponents:
                ox = float(opp["x"]) + float(opp.get("vx", 0.0)) * min(t_ball, 0.45)
                oy = float(opp["y"]) + float(opp.get("vy", 0.0)) * min(t_ball, 0.45)
                d_opp = math.hypot(px - ox, py - oy)
                t_opp = d_opp / defender_speed_mps
                # Margin < 0 -> defender arrives before ball (blocked!)
                margin = t_opp - t_ball
                r = float(1.0 / (1.0 + math.exp(3.2 * margin)))
                if r > max_risk:
                    max_risk = r

        status = "open" if max_risk < 0.35 else ("tight" if max_risk < 0.65 else "blocked")
        lanes.append(PassingLane(
            passer_id=cid,
            receiver_id=int(tm["player_id"]),
            team_id=carrier_team,
            start_xy=(cx, cy),
            end_xy=(tx, ty),
            distance_m=round(dist, 2),
            risk=round(max_risk, 3),
            status=status,
        ))

    # Prefer open & forward/medium-distance lanes
    lanes.sort(key=lambda ln: (ln.risk, abs(ln.distance_m - 10.0)))
    return lanes[:max_lanes]
