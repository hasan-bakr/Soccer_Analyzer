"""Direct 3D multi-view player tracking (Track-in-3D stage 2).

Tracks players directly on the calibrated 3D ground plane using per-frame
multi-view 2D-to-3D detections (`cluster_frame`), IMM-UKF (`PlayerFilter`),
occlusion-aware updates (`continuous.update`), and RTS smoothing.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import _point
from .confirmation import FusionFrame, confirmed_track_starts
from .continuous import _foreground_bottom_occluded, update as continuous_update
from .filter import PlayerFilter
from .fusion import Step, _missing_camera_geometry, _smooth
from .multiview import Detection3D, cluster_frame


@dataclass
class _Track3D:
    global_id: int
    ukf: PlayerFilter
    last_seen: float
    last_xy: np.ndarray
    history: list[Step]
    hits: int = 1
    had_dual: bool = False


def _pair_cost_3d(track: _Track3D, pred_xy: np.ndarray, pred_vel: np.ndarray,
                  pred_cov: np.ndarray, det: Detection3D, geometry,
                  dt: float, *, max_speed_m_s: float, base_gate_m: float):
    delta = det.xy_m - pred_xy
    dist_m = float(np.linalg.norm(delta))
    gate = min(3.5, base_gate_m + max_speed_m_s * dt)
    if not det.is_dual:
        gate *= 0.85
    if dist_m > gate:
        return np.inf

    floor = np.eye(2) * (0.20 ** 2)
    cov = pred_cov[:2, :2] + det.cov_m + floor
    try:
        d2 = float(delta @ np.linalg.solve(cov, delta))
    except np.linalg.LinAlgError:
        return np.inf

    # 3D velocity direction consistency (3D OCM)
    dir_pen = 0.0
    speed = float(np.linalg.norm(pred_vel))
    disp = det.xy_m - track.last_xy
    disp_norm = float(np.linalg.norm(disp))
    if speed >= 1.5 and disp_norm >= 0.15:
        cos_sim = float(np.dot(pred_vel, disp) / (speed * disp_norm))
        dir_pen = 0.35 * (1.0 - cos_sim)

    # Multi-view 2D reprojection consistency
    px_norms = []
    for view in det.views:
        pred_px = geometry.reproject_point(view.camera_id, (pred_xy[0], pred_xy[1], 0.0))
        if np.isfinite(pred_px).all():
            foot_px = _point(view, False)
            box_h = max(view.bbox_xyxy_px[3] - view.bbox_xyxy_px[1], 40.0)
            px_norms.append(float(np.linalg.norm(np.asarray(pred_px) - foot_px) / box_h))
    px_term = 0.30 * (sum(px_norms) / len(px_norms)) if px_norms else 0.0

    return dist_m + 0.15 * float(np.sqrt(max(d2, 0.0))) + dir_pen + px_term


def _assign_pass(track_ids, tracks, forecasts, det_indices, detections, geometry,
                 tick_time, *, max_speed_m_s, base_gate_m, min_swap_margin):
    if not track_ids or not det_indices:
        return {}
    costs = np.full((len(track_ids), len(det_indices)), np.inf)
    for r, gid in enumerate(track_ids):
        track = tracks[gid]
        pred_state, pred_cov, _ = forecasts[gid]
        dt = max(tick_time - track.last_seen, 0.0)
        for c, d_idx in enumerate(det_indices):
            costs[r, c] = _pair_cost_3d(
                track, pred_state[:2], pred_state[2:4], pred_cov,
                detections[d_idx], geometry, dt,
                max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m,
            )
    valid = np.isfinite(costs)
    if not valid.any():
        return {}
    penalty = 100.0 * (min(costs.shape) + 1)
    rows, cols = linear_sum_assignment(np.where(valid, costs, penalty))
    matched = [(int(r), int(c)) for r, c in zip(rows, cols) if valid[r, c]]

    # 2-opt ambiguity check: coast on tight 3D swaps rather than force-swapping.
    accepted = {}
    if min_swap_margin > 0 and len(matched) >= 2:
        ambiguous = set()
        for idx_a, (r1, c1) in enumerate(matched):
            for r2, c2 in matched[idx_a + 1:]:
                swap = (costs[r1, c2] + costs[r2, c1]) - (costs[r1, c1] + costs[r2, c2])
                if np.isfinite(swap) and swap < min_swap_margin:
                    ambiguous.add(r1)
                    ambiguous.add(r2)
        matched = [(r, c) for r, c in matched if r not in ambiguous]

    for r, c in matched:
        accepted[track_ids[r]] = det_indices[c]
    return accepted


def _stitch_3d_segments(
    confirmed: dict[tuple[int, int], list[Step]],
    *, max_gap_s: float = 2.5, max_speed_m_s: float = 8.5,
    base_tol_m: float = 0.65, tol_slope_m_s: float = 4.5, min_margin: float = 0.15,
):
    """Merge non-overlapping confirmed 3D segments via bidirectional 3D velocity matching.

    Returns (stitched_confirmed, gid_remap) where stitched segments share a canonical
    global_id (keeping separate (canonical_gid, start_frame) keys if there is a gap).
    """
    keys = sorted(confirmed.keys(), key=lambda k: (confirmed[k][0].timestamp_s, k[0]))
    if len(keys) < 2:
        return confirmed, {k[0]: k[0] for k in keys}

    # Group segments by current canonical global_id to prevent overlapping chains.
    gid_of = {k: k[0] for k in keys}

    while True:
        by_gid: dict[int, list[tuple[int, int]]] = {}
        for k in keys:
            by_gid.setdefault(gid_of[k], []).append(k)
        for segs in by_gid.values():
            segs.sort(key=lambda k: confirmed[k][0].timestamp_s)

        gids = sorted(by_gid)
        n = len(gids)
        if n < 2:
            break
        costs = np.full((n, n), np.inf)
        for i, ga in enumerate(gids):
            last_step = confirmed[by_gid[ga][-1]][-1]
            t_a = last_step.timestamp_s
            p_a = last_step.state[:2]
            v_a = last_step.state[2:4]
            for j, gb in enumerate(gids):
                if ga == gb:
                    continue
                first_step = confirmed[by_gid[gb][0]][0]
                t_b = first_step.timestamp_s
                dt = t_b - t_a
                if dt <= 0 or dt > max_gap_s:
                    continue
                p_b = first_step.state[:2]
                v_b = first_step.state[2:4]
                if float(np.linalg.norm(p_b - p_a)) > 0.8 + max_speed_m_s * dt:
                    continue
                fwd_err = float(np.linalg.norm(p_b - (p_a + v_a * dt)))
                rev_err = float(np.linalg.norm(p_a - (p_b - v_b * dt)))
                sym_err = 0.5 * (fwd_err + rev_err)
                limit = base_tol_m + tol_slope_m_s * dt
                if sym_err <= limit and max(fwd_err, rev_err) <= 1.6 * limit:
                    costs[i, j] = sym_err / limit

        valid = np.isfinite(costs) & (costs <= 1.0)
        if not valid.any():
            break
        penalty = 10.0 * n
        rows, cols = linear_sum_assignment(np.where(valid, costs, penalty))
        merges: dict[int, int] = {}
        for i, j in zip(rows, cols):
            if not valid[i, j]:
                continue
            c = costs[i, j]
            row_others = [costs[i, k] for k in range(n) if k != j and np.isfinite(costs[i, k])]
            col_others = [costs[k, j] for k in range(n) if k != i and np.isfinite(costs[k, j])]
            if any(o - c < min_margin for o in (*row_others, *col_others)):
                continue
            merges[gids[j]] = gids[i]
        if not merges:
            break

        def root(g):
            while g in merges:
                g = merges[g]
            return g

        for k in keys:
            gid_of[k] = root(gid_of[k])

    gid_remap = {k[0]: gid_of[k] for k in keys}
    stitched = {(gid_of[k], k[1]): confirmed[k] for k in keys}
    return stitched, gid_remap


def track_3d(
    geometry, ticks, association_config, *,
    max_gap_s: float = 0.5,
    max_ground_dist_m: float = 1.8,
    max_speed_m_s: float = 9.0,
    base_gate_m: float = 0.75,
    min_swap_margin: float = 0.10,
    spawn_exclusion_m: float = 1.0,
    max_players: int = 14,
    single_cam_confirm_frames: int = 10,
    stitch_3d: bool = True,
    enable_top_fallback: bool = False,
    enable_jump_3d: bool = False,
    audit=None,
    assignments: dict[tuple[int, str, int], int] | None = None,
):
    """Run direct 3D multi-view tracking across synchronized camera ticks.

    Returns confirmed RTS-smoothed segments keyed by `(global_id, start_frame)`,
    matching the exact output structure of `fusion.fuse(...)`.
    """
    camera_ids = set(geometry.models)
    active: dict[int, _Track3D] = {}
    segments: dict[tuple[int, int], list[Step]] = {}
    segment_had_dual: dict[tuple[int, int], bool] = {}
    raw_assignments: dict[tuple[int, str, int], int] = {}
    next_id = 1

    for frame_index, tick in enumerate(ticks):
        left, right = tick
        timestamps = [v.timestamp_s for views in tick for v in views]
        if not timestamps:
            continue
        end_time = max(timestamps)

        # 1. Per-frame multi-view 2D -> 3D detection clustering (local IDs ignored).
        frame_cache = {}
        detections = cluster_frame(
            geometry, left, right, association_config,
            max_ground_dist_m=max_ground_dist_m,
            enable_top_fallback=enable_top_fallback,
            enable_jump_3d=enable_jump_3d,
            _cache=frame_cache,
        )

        # 2. Expire stale 3D tracks.
        for gid in [g for g, tr in active.items() if end_time - tr.last_seen > max_gap_s]:
            del active[gid]

        # 3. Predict every active track to end_time (keeping prior for RTS).
        forecasts = {}
        for gid, tr in active.items():
            dt = end_time - tr.ukf.timestamp_s
            transition = np.eye(5)
            transition[:2, 2:4] = np.eye(2) * dt
            _, cov = tr.ukf.estimate
            predicted = tr.ukf.copy()
            predicted.predict(end_time)
            forecasts[gid] = (*predicted.estimate, cov @ transition.T)

        # 4. Two-pass Joint 2D+3D assignment (dual-camera detections first, then single-camera).
        dual_indices = [i for i, d in enumerate(detections) if d.is_dual]
        single_indices = [i for i, d in enumerate(detections) if not d.is_dual]

        unmatched_tracks = sorted(active.keys())
        assigned = _assign_pass(
            unmatched_tracks, active, forecasts, dual_indices, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
        )
        rem_tracks = [g for g in unmatched_tracks if g not in assigned]
        assigned_single = _assign_pass(
            rem_tracks, active, forecasts, single_indices, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
        )
        assigned.update(assigned_single)
        used_dets = set(assigned.values())

        # 5. Update matched active tracks & advance coasting tracks.
        for gid, tr in active.items():
            accepted = False
            missing_camera = None
            if gid in assigned:
                det = detections[assigned[gid]]
                views = sorted(det.views, key=lambda v: v.timestamp_s)
                for v in views:
                    raw_assignments[(frame_index, v.camera_id, v.track_id)] = gid
                update_views = (
                    [v for v in views if v.camera_id != det.top_fallback_cam]
                    if det.top_fallback_cam is not None else views
                )
                missing_camera = _missing_camera_geometry(
                    tr.ukf, geometry, tick, update_views, camera_ids, association_config,
                )
                if det.jump_height_m is not None:
                    for v in update_views:
                        if v.timestamp_s >= tr.ukf.timestamp_s:
                            accepted |= tr.ukf.update(
                                geometry, v, foot_weight=0.75, foot_height_m=det.jump_height_m
                            )
                else:
                    accepted = continuous_update(
                        tr.ukf, geometry, update_views, association_config,
                        audit=audit, _cache=frame_cache,
                    )
                if accepted:
                    tr.last_seen = tr.ukf.timestamp_s
                    tr.last_xy = tr.ukf.estimate[0][:2].copy()
                    tr.hits += 1
                    if det.is_dual:
                        tr.had_dual = True
                        for seg_key in segments:
                            if seg_key[0] == gid:
                                segment_had_dual[seg_key] = True
            tr.ukf.predict(end_time)
            tr.history.append(
                Step(frame_index, end_time, accepted, *tr.ukf.estimate, *forecasts[gid], missing_camera)
            )

        # 6. Spawn new 3D tracks from unmatched detections not sitting on top of an alive track.
        alive_positions = [tr.ukf.estimate[0][:2] for tr in active.values()]
        for d_idx, det in enumerate(detections):
            if d_idx in used_dets:
                continue
            if not det.is_dual:
                # Never spawn a new 3D track from a foreground-occluded single-camera box
                # or when the pitch already has max_players active tracks.
                if _foreground_bottom_occluded(det.views[0]) or len(active) >= max_players:
                    continue
            if any(float(np.linalg.norm(det.xy_m - pos)) < spawn_exclusion_m for pos in alive_positions):
                continue
            cov = np.diag([1., 1., 9., 9., association_config.height_sigma_m ** 2])
            cov[:2, :2] = det.cov_m
            ukf = PlayerFilter(
                det.timestamp_s,
                [float(det.xy_m[0]), float(det.xy_m[1]), 0.0, 0.0, association_config.height_prior_m],
                cov,
            )
            ukf.predict(end_time)
            gid = next_id
            next_id += 1
            for v in det.views:
                raw_assignments[(frame_index, v.camera_id, v.track_id)] = gid
            seg_key = (gid, frame_index)
            history = segments.setdefault(seg_key, [])
            segment_had_dual[seg_key] = det.is_dual
            history.append(Step(frame_index, end_time, True, *ukf.estimate, None, None, None, None))
            active[gid] = _Track3D(gid, ukf, det.timestamp_s, det.xy_m.copy(), history,
                                   hits=1, had_dual=det.is_dual)
            alive_positions.append(det.xy_m)

    # 7. Confirm tracks (>= 5 dual-supported or >= single_cam_confirm_frames single-only) & RTS.
    confirmed = {}
    for seg_key, history in segments.items():
        gid, _ = seg_key
        req = 5 if segment_had_dual.get(seg_key, False) else single_cam_confirm_frames
        starts = confirmed_track_starts({
            gid: [FusionFrame(step.frame_index, step.accepted) for step in history]
        }, required_frames=req)
        if gid not in starts:
            continue
        end = max(i for i, step in enumerate(history) if step.accepted)
        history = history[:end + 1]
        _smooth(history)
        start = starts[gid]
        confirmed[gid, start] = [step for step in history if step.frame_index >= start]

    # 8. Stage 3: Offline bidirectional 3D segment stitching.
    gid_remap = {gid: gid for gid, _ in confirmed}
    if stitch_3d and len(confirmed) >= 2:
        confirmed, gid_remap = _stitch_3d_segments(confirmed)

    if assignments is not None:
        confirmed_gids = set(gid_remap)
        for key, raw_gid in raw_assignments.items():
            if raw_gid in confirmed_gids:
                assignments[key] = gid_remap[raw_gid]

    return confirmed
