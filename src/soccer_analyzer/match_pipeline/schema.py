"""Versioned canonical data structures and calibrated pitch/goal geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class GoalPlane:
    """Calibrated 3D rectangular goal mouth plane."""

    side: str  # "left" or "right"
    x_mean: float
    y_min: float
    y_max: float
    z_max: float
    outward_x_sign: float  # -1.0 for left goal, +1.0 for right goal
    corners: tuple[tuple[float, float, float], ...] = ()

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y_min + self.y_max)

    @property
    def width_m(self) -> float:
        return self.y_max - self.y_min


@dataclass(frozen=True)
class PitchGeometry:
    """Calibrated 3D pitch, penalty area, wall, and goal mouth geometry."""

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    wall_x_bounds: tuple[float, float]
    wall_y_bounds: tuple[float, float]
    halfway_x: float
    left_penalty_x_max: float
    right_penalty_x_min: float
    penalty_y_bounds: tuple[float, float]
    left_goal: GoalPlane
    right_goal: GoalPlane


def load_pitch_geometry(scene_path: str | Path) -> PitchGeometry:
    """Load calibrated pitch, penalty boxes, physical walls, and 3D goals from scene.json."""
    scene = json.loads(Path(scene_path).read_text())
    fp = scene["field_points"]
    wgp = scene["wall_goal_points"]

    field_xy = np.asarray([v[:2] for v in fp.values()], dtype=float)
    x_bounds = (float(field_xy[:, 0].min()), float(field_xy[:, 0].max()))
    y_bounds = (float(field_xy[:, 1].min()), float(field_xy[:, 1].max()))

    wall_xy = np.asarray([v[:2] for v in wgp.values()], dtype=float)
    wall_x_bounds = (float(wall_xy[:, 0].min()), float(wall_xy[:, 0].max()))
    wall_y_bounds = (float(wall_xy[:, 1].min()), float(wall_xy[:, 1].max()))

    halfway_pts = [fp[k][0] for k in ("12", "13", "14") if k in fp]
    halfway_x = float(np.mean(halfway_pts)) if halfway_pts else 0.5 * (x_bounds[0] + x_bounds[1])

    left_pen_pts = [fp[k][0] for k in ("3", "4", "5") if k in fp]
    right_pen_pts = [fp[k][0] for k in ("17", "18", "19") if k in fp]
    left_penalty_x_max = float(np.mean(left_pen_pts)) if left_pen_pts else x_bounds[0] + 7.0
    right_penalty_x_min = float(np.mean(right_pen_pts)) if right_pen_pts else x_bounds[1] - 7.0

    pen_y_lo = [fp[k][1] for k in ("2", "3", "16", "17") if k in fp]
    pen_y_hi = [fp[k][1] for k in ("5", "6", "19", "20") if k in fp]
    penalty_y_bounds = (
        float(np.mean(pen_y_lo)) if pen_y_lo else y_bounds[0] + 5.7,
        float(np.mean(pen_y_hi)) if pen_y_hi else y_bounds[1] - 5.7,
    )

    def _goal_from_keys(side: str, keys: tuple[str, ...], outward_sign: float) -> GoalPlane:
        pts = [tuple(float(c) for c in wgp[k][:3]) for k in keys if k in wgp]
        if not pts:
            gx = x_bounds[0] if side == "left" else x_bounds[1]
            yc = 0.5 * (y_bounds[0] + y_bounds[1])
            return GoalPlane(
                side=side,
                x_mean=gx,
                y_min=yc - 2.25,
                y_max=yc + 2.25,
                z_max=2.15,
                outward_x_sign=outward_sign,
            )
        arr = np.asarray(pts, dtype=float)
        return GoalPlane(
            side=side,
            x_mean=float(np.mean(arr[:, 0])),
            y_min=float(np.min(arr[:, 1])),
            y_max=float(np.max(arr[:, 1])),
            z_max=float(np.max(arr[:, 2])),
            outward_x_sign=outward_sign,
            corners=tuple(pts),
        )

    left_goal = _goal_from_keys("left", ("goal:K01", "goal:K02", "goal:K05", "goal:K06"), -1.0)
    right_goal = _goal_from_keys("right", ("goal:K03", "goal:K04", "goal:K07", "goal:K08"), 1.0)

    return PitchGeometry(
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        wall_x_bounds=wall_x_bounds,
        wall_y_bounds=wall_y_bounds,
        halfway_x=halfway_x,
        left_penalty_x_max=left_penalty_x_max,
        right_penalty_x_min=right_penalty_x_min,
        penalty_y_bounds=penalty_y_bounds,
        left_goal=left_goal,
        right_goal=right_goal,
    )


@dataclass
class AppearanceSample:
    frame_idx: int
    timestamp_s: float
    camera_id: str
    lab: tuple[float, float, float]
    weight: float = 1.0


@dataclass
class PlayerTrack:
    global_id: int
    frames: list[list[float]]  # [frame_idx, timestamp_s, x, y, vx, vy]
    team_id: str = "unknown"  # "team_a", "team_b", "gk_left", "gk_right", "unknown"
    team_confidence: float = 0.0
    is_goalkeeper: bool = False
    label: str = ""
    jersey_number: str | None = None
    bib_color: str | None = None
    glove_votes: int = 0
    jersey_lab: tuple[float, float, float] | None = None
    embedding: list[float] | None = None
    appearance_samples: list[AppearanceSample] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.label:
            self.label = f"P{self.global_id}"

    @property
    def start_frame(self) -> int:
        return int(self.frames[0][0]) if self.frames else -1

    @property
    def end_frame(self) -> int:
        return int(self.frames[-1][0]) if self.frames else -1

    @property
    def start_s(self) -> float:
        return float(self.frames[0][1]) if self.frames else 0.0

    @property
    def end_s(self) -> float:
        return float(self.frames[-1][1]) if self.frames else 0.0


@dataclass
class BallFrame:
    frame_idx: int
    timestamp_s: float
    x: float | None = None
    y: float | None = None
    z: float | None = None
    vx: float | None = None
    vy: float | None = None
    vz: float | None = None
    mode: str = "missing"  # "ground", "airborne", "oru", "missing"
    speed_mps: float = 0.0

    @property
    def tracked(self) -> bool:
        return self.x is not None and self.y is not None and self.z is not None


@dataclass
class MatchEvent:
    event_id: int
    event_type: str  # "touch", "pass", "turnover", "shot", "goal"
    frame_idx: int
    timestamp_s: float
    team_id: str
    player_id: int
    target_player_id: int | None = None
    start_xyz: tuple[float, float, float] | None = None
    end_xyz: tuple[float, float, float] | None = None
    speed_kmh: float = 0.0
    distance_m: float = 0.0
    outcome: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OffsideCheck:
    check_id: int
    pass_event_id: int
    frame_idx: int
    timestamp_s: float
    attacking_team: str
    attack_dir: int  # +1 attacking +X (right goal), -1 attacking -X (left goal)
    passer_id: int
    receiver_id: int
    ball_x: float
    second_last_defender_id: int | None
    second_last_defender_x: float
    offside_line_x: float
    receiver_x: float
    margin_m: float  # > 0.0 means offside by margin_m meters
    is_offside: bool
    players_evaluated: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class MatchBundle:
    metadata: dict[str, Any]
    players: dict[int, PlayerTrack]
    ball: list[BallFrame]
    events: list[MatchEvent] = field(default_factory=list)
    offside_checks: list[OffsideCheck] = field(default_factory=list)
    analytics: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata,
            "players": {str(k): asdict(v) for k, v in self.players.items()},
            "ball": [asdict(b) for b in self.ball],
            "events": [asdict(e) for e in self.events],
            "offside_checks": [asdict(o) for o in self.offside_checks],
            "analytics": self.analytics,
        }

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatchBundle":
        players: dict[int, PlayerTrack] = {}
        for k, v in data.get("players", {}).items():
            samples = [
                AppearanceSample(
                    frame_idx=int(s["frame_idx"]),
                    timestamp_s=float(s["timestamp_s"]),
                    camera_id=str(s["camera_id"]),
                    lab=(float(s["lab"][0]), float(s["lab"][1]), float(s["lab"][2])),
                    weight=float(s.get("weight", 1.0)),
                )
                for s in v.get("appearance_samples", [])
            ]
            jlab = v.get("jersey_lab")
            emb = v.get("embedding")
            players[int(k)] = PlayerTrack(
                global_id=int(v["global_id"]),
                frames=[[float(x) for x in row] for row in v.get("frames", [])],
                team_id=str(v.get("team_id", "unknown")),
                team_confidence=float(v.get("team_confidence", 0.0)),
                is_goalkeeper=bool(v.get("is_goalkeeper", False)),
                label=str(v.get("label", f"P{k}")),
                jersey_number=str(v["jersey_number"]) if v.get("jersey_number") is not None else None,
                bib_color=str(v["bib_color"]) if v.get("bib_color") is not None else None,
                glove_votes=int(v.get("glove_votes", 0)),
                jersey_lab=(float(jlab[0]), float(jlab[1]), float(jlab[2])) if jlab else None,
                embedding=[float(x) for x in emb] if emb is not None else None,
                appearance_samples=samples,
            )
        ball = [BallFrame(**b) for b in data.get("ball", [])]
        events = []
        for e in data.get("events", []):
            ev = dict(e)
            if ev.get("start_xyz") is not None:
                ev["start_xyz"] = tuple(float(c) for c in ev["start_xyz"])
            if ev.get("end_xyz") is not None:
                ev["end_xyz"] = tuple(float(c) for c in ev["end_xyz"])
            events.append(MatchEvent(**ev))
        offside_checks = [OffsideCheck(**o) for o in data.get("offside_checks", [])]
        return cls(
            metadata=dict(data.get("metadata", {})),
            players=players,
            ball=ball,
            events=events,
            offside_checks=offside_checks,
            analytics=dict(data.get("analytics", {})),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "MatchBundle":
        return cls.from_dict(json.loads(Path(path).read_text()))
