"""Unified multi-view Ball + Player tracking from a single shared YOLO detection pass."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .player_tracking.association import Config as PlayerAssociationConfig
from .player_tracking.multiview import views_from_raw_boxes
from .player_tracking.tracker_3d import track_3d
from .tracking.ball_3d_ukf import Ball3DUKF, BallUKFConfig
from .tracking.ball_imm_offline import OfflineBallIMM, OfflineConfig
from .tracking.ball_measurement_selection import (
    annotate_measurements,
    selected_frames,
    trajectory_quality,
)
from .tracking.ball_segment_recovery import (
    pixel_errors,
    reassociate_quality_windows,
    refit_segment,
    seed_from_failed_trace,
)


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


def load_wall_bounds(scene_path: str | Path) -> tuple[tuple[float, float], tuple[float, float]]:
    """Load physical wall/enclosure XY bounds from a calibrated scene.json (`wall_goal_points`)."""
    scene = json.loads(Path(scene_path).read_text())
    pts = np.asarray([v[:2] for v in scene["wall_goal_points"].values()], dtype=float)
    return (float(pts[:, 0].min()), float(pts[:, 0].max())), (float(pts[:, 1].min()), float(pts[:, 1].max()))


def _episode_has_boomerang(
    ep_frames: list[dict],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    margin_m: float = 0.75,
) -> bool:
    """Return True if an offline ball episode flies outside the physical walls."""
    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds
    for row in ep_frames:
        xyz = row.get("smoothed_x")
        if xyz is None:
            continue
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        if not np.isfinite([x, y, z]).all():
            return True
        if (
            x < x_lo - margin_m or x > x_hi + margin_m
            or y < y_lo - margin_m or y > y_hi + margin_m
            or z < -0.75 or z > 10.0
        ):
            return True
    return False


def _near_any_player_3d(xy_m, player_xys, radius_m: float = 2.0) -> bool:
    if not player_xys:
        return False
    bx, by = float(xy_m[0]), float(xy_m[1])
    r2 = radius_m * radius_m
    return any((bx - px) ** 2 + (by - py) ** 2 <= r2 for px, py in player_xys)


def _apply_short_gap_oru(
    frames: list[dict],
    merged: list[dict],
    post: list,
    project,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    max_gap_s: float = 0.40,
    max_px_err: float = 35.0,
    gravity: float = 9.81,
) -> set[int]:
    """Observation-centric 3D Physics-ORU for short ball gaps (<= max_gap_s).

    Connects two verified stereo endpoints with either linear ground motion or a
    closed-form gravity parabola, verifies consistency against any interior
    monocular detections, and refreshes endpoint velocity. Returns the set of
    interior frame indices already resolved by ORU (so OfflineBallIMM can skip them).
    """
    resolved: set[int] = set()
    n = len(frames)
    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds
    i = 0
    while i < n - 2:
        if len(frames[i]["observations"]) < 2 or post[i] is None:
            i += 1
            continue
        # Only consider gaps where the immediate next frame is missing stereo (< 2 obs)
        if len(frames[i + 1]["observations"]) >= 2:
            i += 1
            continue
        j = i + 1
        while j < n and len(frames[j]["observations"]) < 2:
            j += 1
        if j >= n or post[j] is None:
            break
        t0 = float(frames[i]["timestamp_s"])
        t1 = float(frames[j]["timestamp_s"])
        span_t = t1 - t0
        if span_t <= 1e-6 or span_t > 0.80:
            i = j
            continue

        p0 = np.asarray(post[i][0][:3], dtype=float)
        p1 = np.asarray(post[j][0][:3], dtype=float)
        is_air = bool(
            p0[2] > 0.25 or p1[2] > 0.25
            or post[i][2] == "air" or post[j][2] == "air"
        )
        # Allow extended ORU bridging (0.40s..0.80s) ONLY for straight rolling ground passes
        # where entry velocity, exit velocity, and displacement vector closely align (no bounce!).
        if span_t > max_gap_s:
            if is_air:
                i = j
                continue
            v_pre = np.asarray(post[i][0][3:5], dtype=float)
            v_post = np.asarray(post[j][0][3:5], dtype=float)
            disp = p1[:2] - p0[:2]
            n_pre = float(np.linalg.norm(v_pre))
            n_post = float(np.linalg.norm(v_post))
            n_disp = float(np.linalg.norm(disp))
            if n_pre < 1.0 or n_post < 0.8 or n_disp < 0.5:
                i = j
                continue
            cos_vv = float(np.dot(v_pre, v_post) / (n_pre * n_post))
            cos_vd = float(np.dot(v_pre, disp) / (n_pre * n_disp))
            if cos_vv < 0.85 or cos_vd < 0.85:
                i = j
                continue
        vx = (p1[0] - p0[0]) / span_t
        vy = (p1[1] - p0[1]) / span_t
        if is_air:
            vz0 = (p1[2] - p0[2] + 0.5 * gravity * span_t * span_t) / span_t
            max_v = float(np.sqrt(vx * vx + vy * vy + max(abs(vz0), abs(vz0 - gravity * span_t)) ** 2))
            if max_v > 35.0:
                i = j
                continue
        else:
            vz0 = 0.0
            if float(np.hypot(vx, vy)) > 30.0:
                i = j
                continue

        # Build interior virtual trajectory & check bounds + monocular pixel consistency
        virtual_states = {}
        mono_errs = []
        valid = True
        for k in range(i, j + 1):
            dt = float(frames[k]["timestamp_s"]) - t0
            x_k = p0[0] + vx * dt
            y_k = p0[1] + vy * dt
            if is_air:
                z_k = max(0.0, p0[2] + vz0 * dt - 0.5 * gravity * dt * dt)
                vz_k = vz0 - gravity * dt
            else:
                z_k = 0.0
                vz_k = 0.0
            if not (x_lo - 0.5 <= x_k <= x_hi + 0.5 and y_lo - 0.5 <= y_k <= y_hi + 0.5 and z_k <= 8.5):
                valid = False
                break
            state6 = np.array([x_k, y_k, z_k, vx, vy, vz_k], dtype=float)
            virtual_states[k] = state6
            if i < k < j and frames[k]["observations"]:
                for o in frames[k]["observations"]:
                    uv = project(o["camera_id"], state6[:3])
                    if not np.isfinite(uv).all():
                        valid = False
                        break
                    mono_errs.append(float(np.linalg.norm(uv - np.asarray(o["pixel_xy"], float))))
                if not valid:
                    break

        if valid and (not mono_errs or float(np.mean(mono_errs)) <= max_px_err):
            mode_name = "air" if is_air else "ground"
            p_cov = post[j][1].copy()
            for k in range(i + 1, j):
                resolved.add(k)
                merged[k].update(
                    offline_applied=True,
                    offline={
                        "timestamp_s": frames[k]["timestamp_s"],
                        "smoothed_x": virtual_states[k].tolist(),
                        "smoothed_P": p_cov.tolist(),
                        "mode": mode_name,
                        "source": "ball_oru_3d",
                        "segment_id": f"oru_{i:06d}_{j:06d}",
                    },
                )
            # ORU velocity refresh at endpoint j
            end_x = post[j][0].copy()
            end_x[3:] = virtual_states[j][3:]
            post[j] = (end_x, post[j][1], mode_name)
        i = j
    return resolved


_BALL_WORKER_STATE: dict = {}


def _make_ball_projectors(geometry):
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

    return project, project_many


def _init_ball_episode_worker(
    geometry, dims, beam_width, hard_physics, measurement_selection,
    local_recovery, x_bounds, y_bounds,
):
    project, project_many = _make_ball_projectors(geometry)
    engine = OfflineBallIMM(
        project,
        OfflineConfig(
            **dims,
            serialize_hypotheses=False,
            beam_width=beam_width,
            soft_physics=not hard_physics,
            measurement_selection=measurement_selection,
        ),
        project_many=project_many,
    )
    _BALL_WORKER_STATE.clear()
    _BALL_WORKER_STATE.update(
        engine=engine,
        project=project,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        measurement_selection=measurement_selection,
        local_recovery=local_recovery,
    )


def _solve_episode_core(
    engine,
    project,
    ep_frames: list[dict],
    ep_seeds: list,
    start: int,
    rel_end: int,
    x: np.ndarray,
    P: np.ndarray,
    mode: str,
    near_player_start: bool,
    end_post_xyz: np.ndarray | None,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    measurement_selection: bool,
    local_recovery: bool,
) -> list[tuple[int, dict]]:
    """Solve one independent offline ball episode and return [(abs_frame_idx, offline_dict)]."""
    def _obs_score(out_frames, r_end):
        errs = []
        for f_obs, row in zip(ep_frames[:r_end + 1], out_frames):
            xyz = row.get("smoothed_x")
            if xyz is None or not f_obs["observations"]:
                continue
            for o in f_obs["observations"]:
                uv = project(o["camera_id"], xyz[:3])
                if np.isfinite(uv).all():
                    errs.append(float(np.linalg.norm(uv - np.asarray(o["pixel_xy"], float))))
                else:
                    errs.append(1e4)
        return float(np.mean(errs)) if errs else 0.0

    result = None
    failure = None
    prefix_rows = None
    try:
        result = engine.run(ep_frames[:rel_end + 1], x, P, mode)
    except ValueError as exc:
        failure = str(exc)
        stop = engine.trace.get("failure", {}).get("index", 1)
        if stop > 1:
            try:
                prefix_rows = engine.run(ep_frames[:stop], x, P, mode)["frames"]
            except ValueError:
                prefix_rows = None

    if local_recovery:
        states = [r["smoothed_x"] for r in result["frames"]] if result else []
        errors = (
            pixel_errors(project, selected_frames(ep_frames[:rel_end + 1], result["frames"]), states)
            if states else [1e6]
        )
        quality = (
            trajectory_quality(project, ep_frames[:rel_end + 1], result["frames"], engine.config.pixel_sigma)
            if result and measurement_selection else []
        )
        quality_reopen = any(
            set(r.get("acceptance_flags", [])) & {
                "local_position_velocity_conflict",
                "selected_measurement_mismatch",
                "no_target_measurement",
            }
            for r in quality
        )
        needs_recovery = (
            failure is not None
            or quality_reopen
            or (errors and float(np.mean(errors)) > 24.0)
        )
        if needs_recovery:
            original_end = rel_end
            target = min(ep_frames[0]["timestamp_s"] + 2.0, ep_frames[rel_end]["timestamp_s"] + 0.28)
            while rel_end + 1 < len(ep_frames) and ep_frames[rel_end + 1]["timestamp_s"] <= target:
                rel_end += 1
            try:
                expanded = engine.run(ep_frames[:rel_end + 1], x, P, mode)
            except ValueError:
                expanded = seed_from_failed_trace(engine, ep_frames[:rel_end + 1])
            if expanded is not None:
                if quality_reopen and not expanded.get("seed_only"):
                    result = expanded
                    failure = None
                    original_end = rel_end
                repaired_frames, audit_rec = refit_segment(
                    engine, ep_frames[:rel_end + 1], x, P, expanded["frames"]
                )
                if repaired_frames is not None:
                    expanded["frames"] = repaired_frames
                    expanded["recovery"] = audit_rec
                    result = expanded
                    failure = None
                elif result is None and not expanded.get("seed_only"):
                    result = expanded
                    failure = None
                else:
                    rel_end = original_end
            else:
                rel_end = original_end

    candidates = []
    if result is not None and not _episode_has_boomerang(result["frames"], x_bounds, y_bounds):
        candidates.append((_obs_score(result["frames"], rel_end), result))

    max_seed_z = max((float(s[2]) for s in ep_seeds[:rel_end + 1] if s is not None), default=0.0)
    if near_player_start or not candidates:
        x_damped = x.copy()
        x_damped[3:] = 0.0
        P_damped = P.copy()
        P_damped[3:, 3:] = np.diag([25.0, 25.0, 16.0])
        contact_modes = ("air", "ground") if max_seed_z > 0.35 or mode == "air" else ("ground",)
        for c_mode in contact_modes:
            try:
                cand_b = engine.run(ep_frames[:rel_end + 1], x_damped, P_damped, c_mode)
                if not _episode_has_boomerang(cand_b["frames"], x_bounds, y_bounds):
                    candidates.append((_obs_score(cand_b["frames"], rel_end), cand_b))
            except ValueError:
                continue

    updates: list[tuple[int, dict]] = []
    abs_end = start + rel_end
    seg_id = f"{start:06d}_{abs_end:06d}"
    if candidates:
        candidates.sort(key=lambda item: item[0])
        chosen = candidates[0][1]
        if measurement_selection:
            if local_recovery:
                chosen["frames"], _ = reassociate_quality_windows(
                    engine, ep_frames[:rel_end + 1], chosen["frames"], robust=False
                )
            chosen["frames"] = trajectory_quality(
                project, ep_frames[:rel_end + 1], chosen["frames"], engine.config.pixel_sigma
            )
        for offset, row in enumerate(chosen["frames"]):
            row["segment_id"] = seg_id
            updates.append((start + offset, row))
    elif near_player_start and end_post_xyz is not None and max_seed_z < 0.8 and rel_end <= 35:
        P_damped = P.copy()
        P_damped[3:, 3:] = np.diag([9.0, 9.0, 4.0])
        p0 = np.clip(x[:3], [x_bounds[0], y_bounds[0], 0.0], [x_bounds[1], y_bounds[1], 8.0])
        p1 = np.clip(end_post_xyz, [x_bounds[0], y_bounds[0], 0.0], [x_bounds[1], y_bounds[1], 8.0])
        span = max(rel_end, 1)
        dt_span = max(ep_frames[rel_end]["timestamp_s"] - ep_frames[0]["timestamp_s"], 1e-3)
        for offset in range(rel_end + 1):
            alpha = offset / span
            interp_xyz = (1.0 - alpha) * p0 + alpha * p1
            interp_v = (p1 - p0) / dt_span
            state6 = np.r_[interp_xyz, interp_v]
            updates.append((
                start + offset,
                {
                    "timestamp_s": ep_frames[offset]["timestamp_s"],
                    "smoothed_x": state6.tolist(),
                    "smoothed_P": P_damped.tolist(),
                    "mode": "ground",
                    "source": "player_contact_clamp",
                    "segment_id": seg_id,
                },
            ))
    elif prefix_rows is not None and not _episode_has_boomerang(prefix_rows, x_bounds, y_bounds):
        for offset, row in enumerate(prefix_rows):
            row.update(solution_status="provisional", source="preserved_prefix")
            updates.append((start + offset, row))
    return updates


def _run_ball_episode_worker(spec):
    st = _BALL_WORKER_STATE
    return _solve_episode_core(
        st["engine"],
        st["project"],
        *spec,
        st["x_bounds"],
        st["y_bounds"],
        st["measurement_selection"],
        st["local_recovery"],
    )


def track_ball_offline(
    geometry,
    ball_rows: list[dict],
    *,
    player_positions_by_frame: dict[int, list[tuple[float, float]]] | None = None,
    wall_bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    camera_sizes: dict[str, tuple[int, int]] | None = None,
    enable_ball_oru: bool = True,
    measurement_selection: bool = True,
    local_recovery: bool = True,
    max_workers: int | None = None,
    beam_width: int = 12,
    stereo_context: int = 5,
    hard_physics: bool = False,
) -> list[dict]:
    """Run in-process Ball 3D IMM-UKF + multi-core offline episode recovery."""
    if not ball_rows:
        return []

    project, project_many = _make_ball_projectors(geometry)

    frames = [
        {
            "timestamp_s": r["timestamp_s"],
            "observations": r["observations"],
            "players": r.get("players", []),
        }
        for r in ball_rows
    ]
    if measurement_selection:
        sizes = camera_sizes or {cam: (3840, 2160) for cam in geometry.models}
        frames = annotate_measurements(frames, geometry.models, sizes)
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
    x_bounds, y_bounds = (
        wall_bounds_xy
        if wall_bounds_xy is not None
        else ((0.0, geometry.field_length_m), (0.0, geometry.field_width_m))
    )
    baseline = Ball3DUKF(
        project,
        BallUKFConfig(**dims, wall_bounds_xy=(x_bounds, y_bounds)),
        project_many=project_many,
    )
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
            measurement_selection=measurement_selection,
        ),
        project_many=project_many,
    )
    merged = [
        dict(
            r,
            offline_applied=False,
            observations=f["observations"],
            epipolar=f.get("epipolar"),
            returned_cameras=f.get("returned_cameras", []),
        )
        for r, f in zip(base_rows, frames)
    ]

    oru_resolved = (
        _apply_short_gap_oru(frames, merged, post, project, x_bounds, y_bounds)
        if enable_ball_oru else set()
    )

    # Collect independent offline episodes anchored on the forward Ball3DUKF pass.
    episode_specs = []
    k = 1
    while k < len(frames):
        if k in oru_resolved:
            k += 1
            continue
        needs_episode = (
            len(frames[k]["observations"]) < 2
            or (
                measurement_selection
                and (frames[k].get("conflict_id") or frames[k].get("motion_event_candidate"))
            )
        )
        if not needs_episode or post[k - 1] is None:
            k += 1
            continue
        start = k - 1
        j = k
        streak = 0
        while j < len(frames):
            stereo_ok = len(frames[j]["observations"]) == 2 and not (
                measurement_selection
                and frames[j].get("epipolar")
                and frames[j]["epipolar"].get("normalized", 0.0) > 3.0
            )
            streak = streak + 1 if stereo_ok else 0
            if streak >= stereo_context:
                break
            j += 1
        end = min(j, len(frames) - 1)
        x, P, mode = post[start]

        near_player_start = False
        if player_positions_by_frame is not None:
            near_player_start = _near_any_player_3d(
                x[:2], player_positions_by_frame.get(start, ()), radius_m=2.0
            )
            if near_player_start and start + 1 <= end:
                frames[start + 1]["motion_event_candidate"] = True
            if end > start + 1 and post[end] is not None:
                if _near_any_player_3d(
                    post[end][0][:2], player_positions_by_frame.get(end, ()), radius_m=2.0
                ):
                    frames[end]["motion_event_candidate"] = True

        # Include up to +0.28 s lookahead slice so local_recovery can expand if needed
        pad_end = end
        target_pad = min(frames[start]["timestamp_s"] + 2.0, frames[end]["timestamp_s"] + 0.28)
        while pad_end + 1 < len(frames) and frames[pad_end + 1]["timestamp_s"] <= target_pad:
            pad_end += 1

        ep_frames = frames[start:pad_end + 1]
        ep_seeds = [ball_rows[idx].get("stereo_seed") for idx in range(start, pad_end + 1)]
        end_post_xyz = post[end][0][:3].copy() if post[end] is not None else None
        episode_specs.append((
            ep_frames,
            ep_seeds,
            start,
            end - start,
            x.copy(),
            P.copy(),
            mode,
            near_player_start,
            end_post_xyz,
        ))
        k = end + 1

    workers = (
        max_workers
        if max_workers is not None
        else min(os.cpu_count() or 1, 4)
    )
    if len(episode_specs) >= 4 and workers > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(episode_specs)),
            mp_context=ctx,
            initializer=_init_ball_episode_worker,
            initargs=(
                geometry, dims, beam_width, hard_physics,
                measurement_selection, local_recovery, x_bounds, y_bounds,
            ),
        ) as pool:
            all_updates = list(pool.map(_run_ball_episode_worker, episode_specs))
    else:
        all_updates = [
            _solve_episode_core(
                engine, project, *spec,
                x_bounds, y_bounds, measurement_selection, local_recovery,
            )
            for spec in episode_specs
        ]

    for updates in all_updates:
        for frame_idx, row in updates:
            merged[frame_idx].update(offline_applied=True, offline=row)

    _apply_monocular_shot_recovery(geometry, merged, frames, x_bounds, y_bounds)
    return merged


def ball_row_to_frame(fidx: int, row: dict) -> dict:
    """Extract canonical ``(x, y, z, vx, vy, vz, mode)`` from a ``track_ball_offline`` row."""
    ts = float(row["timestamp_s"])
    off = row.get("offline") if row.get("offline_applied") else None
    if off and off.get("smoothed_x") is not None:
        s = off["smoothed_x"]
        vx, vy, vz = float(s[3]), float(s[4]), float(s[5])
        return {
            "frame_idx": fidx,
            "timestamp_s": ts,
            "x": float(s[0]),
            "y": float(s[1]),
            "z": max(0.0, float(s[2])),
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "mode": str(off.get("mode", "ground")),
            "speed_mps": float(np.sqrt(vx * vx + vy * vy + vz * vz)),
        }
    xyz = row.get("xyz_m")
    if xyz is not None:
        vel = row.get("velocity_mps") or row.get("velocity_m_s") or [0.0, 0.0, 0.0]
        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        st = str(row.get("mode") or row.get("state") or "ground")
        mode = "air" if "air" in st else "ground"
        return {
            "frame_idx": fidx,
            "timestamp_s": ts,
            "x": float(xyz[0]),
            "y": float(xyz[1]),
            "z": max(0.0, float(xyz[2])),
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "mode": mode,
            "speed_mps": float(np.sqrt(vx * vx + vy * vy + vz * vz)),
        }
    return {"frame_idx": fidx, "timestamp_s": ts}


def _apply_monocular_shot_recovery(
    geometry,
    merged: list[dict],
    frames: list[dict],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    min_conf: float = 0.50,
    min_detections: int = 3,
    max_gap_frames: int = 300,
    max_step_gap_frames: int = 10,
    max_ball_speed_mps: float = 35.0,
) -> int:
    """Bidirectional (forward + backward) isolated monocular ball recovery inside stereo gaps.

    Runs strictly post-hoc inside unobserved gaps so single-camera projection noise never
    contaminates the primary stereo IMM-UKF state. Chains high-confidence, spatially continuous,
    moving single-camera detections forward from the pre-gap stereo anchor and backward from the
    post-gap stereo anchor, rejecting static false-positive reflections.
    """
    n = len(merged)
    recovered = 0
    x_lo, x_hi = x_bounds
    y_lo, y_hi = y_bounds

    def _has_real_state(idx: int) -> bool:
        row = merged[idx]
        if row.get("offline_applied") and row.get("offline") and row["offline"].get("smoothed_x") is not None:
            return True
        if row.get("xyz_m") is not None and row.get("real_observation", True):
            return True
        return False

    def _get_xyz(idx: int) -> np.ndarray | None:
        row = merged[idx]
        if row.get("offline_applied") and row.get("offline") and row["offline"].get("smoothed_x") is not None:
            return np.asarray(row["offline"]["smoothed_x"][:3], dtype=float)
        if row.get("xyz_m") is not None:
            return np.asarray(row["xyz_m"][:3], dtype=float)
        return None

    def _frame_candidates(k: int) -> list[tuple[float, np.ndarray]]:
        cands: list[tuple[float, np.ndarray]] = []
        for ob in (frames[k].get("observations") or []):
            conf = float(ob.get("confidence", 0.0))
            if conf < min_conf:
                continue
            try:
                fxy = geometry.project_ground_point(ob["camera_id"], ob["pixel_xy"])
                xy = geometry.field_to_world_xy(fxy)
            except Exception:
                continue
            if xy is None or not np.all(np.isfinite(xy)):
                continue
            wx, wy = float(xy[0]), float(xy[1])
            if not (x_lo - 0.5 <= wx <= x_hi + 0.5 and y_lo - 0.5 <= wy <= y_hi + 0.5):
                continue
            cands.append((conf, np.array([wx, wy, 0.0], dtype=float)))
        return cands

    def _chain_from_anchor(
        k_iter: list[int],
        anchor_k: int | None,
        anchor_xyz: np.ndarray | None,
        *,
        min_disp_m: float,
    ) -> list[tuple[int, float, np.ndarray]]:
        if anchor_k is None or anchor_xyz is None:
            return []
        chain: list[tuple[int, float, np.ndarray]] = []
        last_k = anchor_k
        last_t = float(frames[anchor_k]["timestamp_s"])
        last_xy = anchor_xyz[:2].copy()
        for k in k_iter:
            step_lim = 25 if not chain else max_step_gap_frames
            if abs(k - last_k) > step_lim:
                break
            cands = _frame_candidates(k)
            if not cands:
                continue
            ts_k = float(frames[k]["timestamp_s"])
            dt = max(abs(ts_k - last_t), 0.04)
            gate_m = 2.0 + max_ball_speed_mps * dt
            best = None
            best_d = 1e9
            for conf, xyz in cands:
                d = float(np.linalg.norm(xyz[:2] - last_xy))
                if d <= gate_m and d < best_d:
                    best_d = d
                    best = xyz
            if best is not None:
                chain.append((k, ts_k, best))
                last_k = k
                last_t = ts_k
                last_xy = best[:2].copy()
        if len(chain) < min_detections:
            return []
        chain.sort(key=lambda item: item[0])
        xs = [p[2][0] for p in chain]
        ys = [p[2][1] for p in chain]
        span_m = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        if span_m < min_disp_m:
            return []
        return chain

    i = 0
    while i < n:
        if _has_real_state(i):
            i += 1
            continue
        j = i
        while j < n and not _has_real_state(j):
            j += 1
        gap_len = j - i
        if 2 <= gap_len <= max_gap_frames:
            anchor_prev = _get_xyz(i - 1) if i > 0 else None
            anchor_next = _get_xyz(j) if j < n else None
            min_disp = 0.25 if gap_len <= 45 else 1.0

            fwd_chain = _chain_from_anchor(list(range(i, j)), i - 1 if i > 0 else None, anchor_prev, min_disp_m=min_disp)
            bwd_chain = _chain_from_anchor(list(range(j - 1, i - 1, -1)), j if j < n else None, anchor_next, min_disp_m=min_disp)

            by_k: dict[int, tuple[int, float, np.ndarray]] = {}
            for item in fwd_chain:
                by_k[item[0]] = item
            for item in bwd_chain:
                by_k.setdefault(item[0], item)
            mono_pts = [by_k[k] for k in sorted(by_k)]

            if len(mono_pts) >= min_detections:
                for kf in range(i, j):
                    if not merged[kf].get("offline_applied") and not merged[kf].get("real_observation", True):
                        merged[kf]["xyz_m"] = None
                        merged[kf]["velocity_mps"] = None

                for m_idx, (k, ts, xyz) in enumerate(mono_pts):
                    if m_idx == 0:
                        dt = max(mono_pts[1][1] - ts, 1e-3)
                        vel = (mono_pts[1][2] - xyz) / dt
                    elif m_idx == len(mono_pts) - 1:
                        dt = max(ts - mono_pts[m_idx - 1][1], 1e-3)
                        vel = (xyz - mono_pts[m_idx - 1][2]) / dt
                    else:
                        dt = max(mono_pts[m_idx + 1][1] - mono_pts[m_idx - 1][1], 1e-3)
                        vel = (mono_pts[m_idx + 1][2] - mono_pts[m_idx - 1][2]) / dt
                    spd = float(np.linalg.norm(vel))
                    if spd > max_ball_speed_mps:
                        vel = vel * (max_ball_speed_mps / spd)
                    state6 = np.r_[xyz, vel]
                    merged[k].update(
                        offline_applied=True,
                        offline={
                            "timestamp_s": ts,
                            "smoothed_x": state6.tolist(),
                            "smoothed_P": np.diag([0.35, 0.35, 0.5, 4.0, 4.0, 4.0]).tolist(),
                            "mode": "ground",
                            "source": "monocular_shot_recovery",
                        },
                    )
                    recovered += 1
                    if m_idx + 1 < len(mono_pts):
                        k_next, ts_next, xyz_next = mono_pts[m_idx + 1]
                        if 1 < (k_next - k) <= 8:
                            dt_seg = max(ts_next - ts, 1e-3)
                            v_seg = (xyz_next - xyz) / dt_seg
                            spd_s = float(np.linalg.norm(v_seg))
                            if spd_s <= max_ball_speed_mps:
                                for kf in range(k + 1, k_next):
                                    tf = float(frames[kf]["timestamp_s"])
                                    a = (tf - ts) / dt_seg
                                    xf = (1.0 - a) * xyz + a * xyz_next
                                    merged[kf].update(
                                        offline_applied=True,
                                        offline={
                                            "timestamp_s": tf,
                                            "smoothed_x": np.r_[xf, v_seg].tolist(),
                                            "smoothed_P": np.diag([0.5, 0.5, 0.6, 6.0, 6.0, 6.0]).tolist(),
                                            "mode": "ground",
                                            "source": "monocular_shot_bridge",
                                        },
                                    )
                                    recovered += 1
        i = j
    return recovered


def track_match(
    geometry,
    ball_rows: list[dict],
    player_ticks: list[tuple[list, list]],
    *,
    player_config: PlayerAssociationConfig = DEFAULT_PLAYER_CONFIG,
    wall_bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    enable_top_fallback: bool = True,
    enable_jump_3d: bool = False,
    parallel: bool = True,
) -> MatchTrackingResult:
    """Run Player Track-in-3D and player-aware Ball IMM-UKF from shared detections."""
    timings: dict[str, float] = {}
    t_total = time.perf_counter()

    t_p = time.perf_counter()
    player_assignments = {}
    player_tracks = track_3d(
        geometry,
        player_ticks,
        player_config,
        enable_top_fallback=enable_top_fallback,
        enable_jump_3d=enable_jump_3d,
        audit=None,
        assignments=player_assignments,
    )
    timings["players_s"] = time.perf_counter() - t_p

    player_positions_by_frame: dict[int, list[tuple[float, float]]] = {}
    for hist in player_tracks.values():
        for step in hist:
            player_positions_by_frame.setdefault(step.frame_index, []).append(
                (float(step.state[0]), float(step.state[1]))
            )

    t_b = time.perf_counter()
    ball_frames = track_ball_offline(
        geometry,
        ball_rows,
        player_positions_by_frame=player_positions_by_frame,
        wall_bounds_xy=wall_bounds_xy,
    )
    timings["ball_s"] = time.perf_counter() - t_b

    timings["tracking_total_s"] = time.perf_counter() - t_total
    return MatchTrackingResult(
        ball_frames=ball_frames,
        player_tracks=player_tracks,
        player_assignments=player_assignments,
        timings=timings,
    )
