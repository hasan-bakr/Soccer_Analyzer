"""Unified multi-view Ball + Player tracking from a single shared YOLO detection pass."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import cv2
import numpy as np

from .player_tracking.association import Config as PlayerAssociationConfig
from .player_tracking.multiview import views_from_raw_boxes
from .player_tracking.tracker_3d import track_3d
from .tracking.ball_3d_ukf import Ball3DUKF, BallUKFConfig
from .tracking.ball_imm_offline import OfflineBallIMM, OfflineConfig


DEFAULT_PLAYER_CONFIG = PlayerAssociationConfig(
    1.76, 0.08, 8, 0.025, 12, 0.45, (1.45, 2.1), 0.25,
    ground_sigma_floor_m=0.35,
    head_height_range_m=(1.15, 2.35),
)


@dataclass
class MatchTrackingResult:
    ball_frames: list[dict]
    player_tracks: dict
    player_assignments: dict
    timings: dict[str, float]


def extract_frame_detections(
    geometry,
    timestamp_s: float,
    cam_boxes: dict[str, np.ndarray],
    *,
    cameras: tuple[str, str] = ("cam1", "cam2"),
    ball_conf: float = 0.50,
    player_conf: float = 0.22,
):
    """Split one synchronized frame pair's raw YOLO detections into ball and player inputs.

    `cam_boxes[cam]` is an `(N, 6)` array of `[x1, y1, x2, y2, conf, cls]` in native
    camera pixel coordinates (e.g. 3840x2160), where `cls 0 = ball` and `cls 1 = player`.
    """
    observations = []
    player_views = []
    for cam in cameras:
        det = cam_boxes.get(cam)
        if det is None or len(det) == 0:
            player_views.append([])
            continue
        cls = det[:, 5]
        # Ball: highest-confidence detection above ball_conf
        ball_mask = (cls == 0) & (det[:, 4] >= ball_conf)
        if ball_mask.any():
            balls = det[ball_mask]
            x1, y1, x2, y2, conf, _ = balls[int(np.argmax(balls[:, 4]))]
            observations.append({
                "camera_id": cam,
                "pixel_xy": [float((x1 + x2) * 0.5), float((y1 + y2) * 0.5)],
                "confidence": float(conf),
            })
        # Players: all detections above player_conf -> Track-in-3D View objects directly
        player_mask = (cls == 1) & (det[:, 4] >= player_conf)
        if player_mask.any():
            p = det[player_mask]
            views = views_from_raw_boxes(
                cam, timestamp_s, p[:, :4], scores=p[:, 4], min_score=player_conf
            )
        else:
            views = []
        player_views.append(views)

    ball_row = {"timestamp_s": float(timestamp_s), "observations": observations}
    if len(observations) == 2:
        a, b = observations[0]["pixel_xy"], observations[1]["pixel_xy"]
        xyz = geometry.triangulate_ball_point(a, b)
        if xyz is not None and geometry.triangulation_reprojection_error(a, b, xyz)["max"] < 100.0:
            ball_row["stereo_seed"] = [
                float(xyz[0]),
                float(xyz[1]),
                max(0.0, float(xyz[2] * geometry.z_height_sign)),
            ]
    return ball_row, (player_views[0], player_views[1])


def track_ball_offline(
    geometry,
    ball_rows: list[dict],
    *,
    beam_width: int = 12,
    stereo_context: int = 5,
    hard_physics: bool = False,
) -> list[dict]:
    """Run in-process Ball 3D IMM-UKF + offline episode smoothing (no subprocess/disk I/O)."""
    if not ball_rows:
        return []

    def project_many(cam, points):
        xyz = np.asarray(points, dtype=float).copy()
        xyz[:, 2] /= geometry.z_height_sign
        model = geometry.models[cam]
        depth = xyz @ model.R[2] + model.t[2]
        valid = np.isfinite(xyz).all(axis=1) & (depth > 0.01)
        result = np.full((len(xyz), 2), np.nan)
        if valid.any():
            pixels, _ = cv2.projectPoints(
                xyz[valid], model._rvec, model.t, model.K, model.dist
            )
            result[valid] = pixels.reshape(-1, 2)
        return result

    def project(cam, point):
        xyz = np.asarray(point, dtype=float).copy()
        xyz[2] /= geometry.z_height_sign
        model = geometry.models[cam]
        if (model.R[2] @ xyz + model.t[2]) <= 0.01:
            return np.full(2, np.nan)
        pixels, _ = cv2.projectPoints(
            xyz.reshape(1, 3), model._rvec, model.t, model.K, model.dist
        )
        return pixels.reshape(2)

    frames = [
        {
            "timestamp_s": r["timestamp_s"],
            "observations": r["observations"],
            "players": r.get("players", []),
        }
        for r in ball_rows
    ]
    for k in range(2, len(frames)):
        evidence = []
        for cam in {o["camera_id"] for o in frames[k]["observations"]}:
            seq = [
                next((o for o in frames[j]["observations"] if o["camera_id"] == cam), None)
                for j in range(k - 2, k + 1)
            ]
            if any(o is None or o.get("confidence", 0.0) < 0.8 for o in seq):
                continue
            dt1 = frames[k - 1]["timestamp_s"] - frames[k - 2]["timestamp_s"]
            dt2 = frames[k]["timestamp_s"] - frames[k - 1]["timestamp_s"]
            if not (0 < dt1 <= 0.1 and 0 < dt2 <= 0.1):
                continue
            v1 = (np.array(seq[1]["pixel_xy"]) - seq[0]["pixel_xy"]) / dt1
            v2 = (np.array(seq[2]["pixel_xy"]) - seq[1]["pixel_xy"]) / dt2
            if np.linalg.norm(v2 - v1) > 200 and max(np.linalg.norm(v1), np.linalg.norm(v2)) < 6000:
                evidence.append({"camera_id": cam, "pixel_velocity_change": float(np.linalg.norm(v2 - v1))})
        frames[k]["motion_event_candidate"] = bool(evidence)
        frames[k]["motion_event_evidence"] = evidence

    dims = {"field_length_m": geometry.field_length_m, "field_width_m": geometry.field_width_m}
    baseline = Ball3DUKF(project, BallUKFConfig(**dims), project_many=project_many)
    post = []
    base_rows = []
    for r, f in zip(ball_rows, frames):
        res = baseline.step(f["timestamp_s"], f["observations"], r.get("stereo_seed"))
        base_rows.append(res)
        post.append(
            None if res["xyz_m"] is None
            else (baseline.x.copy(), baseline.P.copy(), "air" if baseline.airborne else "ground")
        )

    engine = OfflineBallIMM(
        project,
        OfflineConfig(
            **dims,
            serialize_hypotheses=False,
            beam_width=beam_width,
            soft_physics=not hard_physics,
        ),
        project_many=project_many,
    )
    merged = [
        dict(r, offline_applied=False, observations=f["observations"])
        for r, f in zip(base_rows, frames)
    ]

    k = 1
    while k < len(frames):
        if len(frames[k]["observations"]) >= 2 or post[k - 1] is None:
            k += 1
            continue
        start = k - 1
        j = k
        streak = 0
        while j < len(frames):
            streak = streak + 1 if len(frames[j]["observations"]) == 2 else 0
            if streak >= stereo_context:
                break
            j += 1
        end = min(j, len(frames) - 1)
        x, P, mode = post[start]
        result = None
        try:
            result = engine.run(frames[start:end + 1], x, P, mode)
        except ValueError:
            stop = engine.trace.get("failure", {}).get("index", 1)
            if stop > 1:
                prefix = engine.run(frames[start:start + stop], x, P, mode)
                for index, row in enumerate(prefix["frames"], start):
                    row.update(solution_status="provisional", source="preserved_prefix")
                    merged[index].update(offline_applied=True, offline=row)
        if result is not None:
            for index, row in enumerate(result["frames"], start):
                row["segment_id"] = f"{start:06d}_{end:06d}"
                merged[index].update(offline_applied=True, offline=row)
            last = result["frames"][-1]
            post[end] = (
                np.asarray(last["smoothed_x"], dtype=float),
                np.asarray(last["smoothed_P"], dtype=float),
                "air" if last["mode"] in ("flight", "free_flight") else "ground",
            )
        k = end + 1

    return merged


def track_match(
    geometry,
    ball_rows: list[dict],
    player_ticks: list[tuple[list, list]],
    *,
    player_config: PlayerAssociationConfig = DEFAULT_PLAYER_CONFIG,
    enable_top_fallback: bool = True,
    enable_jump_3d: bool = False,
    parallel: bool = True,
) -> MatchTrackingResult:
    """Run Ball IMM-UKF + offline smoothing and Player Track-in-3D from shared detections."""
    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    def _run_ball():
        t0 = time.perf_counter()
        res = track_ball_offline(geometry, ball_rows)
        timings["ball_s"] = time.perf_counter() - t0
        return res

    def _run_players():
        t0 = time.perf_counter()
        assignments = {}
        res = track_3d(
            geometry,
            player_ticks,
            player_config,
            enable_top_fallback=enable_top_fallback,
            enable_jump_3d=enable_jump_3d,
            audit=None,
            assignments=assignments,
        )
        timings["players_s"] = time.perf_counter() - t0
        return res, assignments

    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ball = pool.submit(_run_ball)
            f_players = pool.submit(_run_players)
            ball_frames = f_ball.result()
            player_tracks, player_assignments = f_players.result()
    else:
        ball_frames = _run_ball()
        player_tracks, player_assignments = _run_players()

    timings["tracking_total_s"] = time.perf_counter() - t_total
    return MatchTrackingResult(
        ball_frames=ball_frames,
        player_tracks=player_tracks,
        player_assignments=player_assignments,
        timings=timings,
    )
