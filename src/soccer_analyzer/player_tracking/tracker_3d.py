"""Direct 3D multi-view player tracking with Closed-World 3D Ghost Memory Bank.

Architecture:
1. Per-frame multi-view 2D-to-3D detection clustering (`cluster_frame`).
2. Active 3D IMM-UKF tracks with overlap-safe background mean-centered ReID EMA.
3. Short coasting (`max_coast_s = 0.25 s`) with clean tail trimming: stalled tracks move
   into `GhostMemoryBank` instead of drifting over real players or being deleted.
4. Tentative confirmation (`5` dual / `10` single frames) followed by global Hungarian
   re-association against `GhostMemoryBank` (enforcing closed-world `max_players` roster
   conservation so exiting players re-bind to entering ghost IDs).
5. Per-segment RTS smoothing (`_smooth`).
"""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import _point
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
    missed: int = 0
    had_dual: bool = False
    ema_embedding: np.ndarray | None = None
    is_confirmed: bool = False
    raw_keys: list[tuple[int, str, int]] = field(default_factory=list)


@dataclass
class _GhostTrack:
    global_id: int
    last_seen: float
    last_frame: int
    last_xy: np.ndarray
    last_vel: np.ndarray
    ema_embedding: np.ndarray | None
    had_dual: bool = True


def _cosine_distance(a: np.ndarray, b: np.ndarray, bg_mean: np.ndarray | None = None) -> float:
    """Cosine distance in [0, 1] between two embeddings (optionally background mean-centered)."""
    if bg_mean is not None:
        ca = a - bg_mean
        cb = b - bg_mean
        na = float(np.linalg.norm(ca))
        nb = float(np.linalg.norm(cb))
        if na > 1e-6 and nb > 1e-6:
            return 0.5 * (1.0 - float(np.clip(np.dot(ca / na, cb / nb), -1.0, 1.0)))
    return 0.5 * (1.0 - float(np.clip(np.dot(a, b), -1.0, 1.0)))


def _trim_coasting_tail(history: list[Step]) -> list[Step]:
    """Drop trailing unaccepted coasting steps so a parked/lost track never overlaps its successor."""
    last_acc = -1
    for i in range(len(history) - 1, -1, -1):
        if history[i].accepted:
            last_acc = i
            break
    if last_acc < 0:
        return []
    return history[:last_acc + 1]


class GhostMemoryBank:
    """Closed-world 3D memory bank preserving lost player identities across occlusions/gaps."""

    def __init__(self, *, max_players: int = 14, ghost_ttl_s: float = 30.0):
        self.max_players = int(max_players)
        self.ghost_ttl_s = float(ghost_ttl_s)
        self.ghosts: dict[int, _GhostTrack] = {}
        self.roster_ids: set[int] = set()

    @property
    def roster_full(self) -> bool:
        return len(self.roster_ids) >= self.max_players

    def register_confirmed(self, gid: int) -> None:
        self.roster_ids.add(gid)
        self.ghosts.pop(gid, None)

    def move_to_ghost(self, track: _Track3D) -> list[Step]:
        """Trim trailing coasting steps and archive the track's last accepted 3D state + ReID EMA."""
        trimmed = _trim_coasting_tail(track.history)
        if trimmed:
            last = trimmed[-1]
            self.ghosts[track.global_id] = _GhostTrack(
                global_id=track.global_id,
                last_seen=float(last.timestamp_s),
                last_frame=int(last.frame_index),
                last_xy=np.asarray(last.state[:2], dtype=float).copy(),
                last_vel=np.asarray(last.state[2:4], dtype=float).copy(),
                ema_embedding=track.ema_embedding.copy() if track.ema_embedding is not None else None,
                had_dual=track.had_dual,
            )
        return trimmed

    def cleanup(self, current_time_s: float) -> None:
        expired = [
            gid for gid, g in self.ghosts.items()
            if current_time_s - g.last_seen > self.ghost_ttl_s
        ]
        for gid in expired:
            del self.ghosts[gid]

    def match_candidates(
        self,
        candidates: list[_Track3D],
        *,
        bg_mean: np.ndarray | None = None,
        max_speed_m_s: float = 8.5,
        reid_max_cos_dist: float = 0.48,
        force_closed_world: bool = False,
    ) -> dict[int, int]:
        """Globally match newly confirmed tentative tracks to ghost players via Hungarian assignment.

        Returns mapping ``{candidate_temp_id: matched_ghost_global_id}``.
        """
        if not candidates or not self.ghosts:
            return {}

        ghost_list = [self.ghosts[g] for g in sorted(self.ghosts)]
        n_c = len(candidates)
        n_g = len(ghost_list)
        costs = np.full((n_c, n_g), np.inf, dtype=float)

        cos_limit = 0.68 if force_closed_world else reid_max_cos_dist
        for r, cand in enumerate(candidates):
            trimmed = _trim_coasting_tail(cand.history)
            if not trimmed:
                continue
            c_first = trimmed[0]
            c_t = float(c_first.timestamp_s)
            c_xy = np.asarray(c_first.state[:2], dtype=float)
            c_vel = np.asarray(c_first.state[2:4], dtype=float)
            for c, ghost in enumerate(ghost_list):
                dt = c_t - ghost.last_seen
                # Allow tiny micro-overlap (<= 0.20 s) when tentative spawned just before ghost coast ended
                if dt < -0.20 or dt > self.ghost_ttl_s:
                    continue
                dt_eff = max(dt, 0.04)
                dist_m = float(np.linalg.norm(c_xy - ghost.last_xy))
                if dt_eff <= 4.0:
                    max_reach = (2.2 if force_closed_world else 1.6) + max_speed_m_s * dt_eff
                else:
                    # SportsMOT/SoccerNet principle: relax kinematic gate on long re-entries
                    max_reach = min(45.0, 2.5 + max_speed_m_s * dt_eff)
                if dist_m > max_reach:
                    continue

                cos_d = None
                if ghost.ema_embedding is not None and cand.ema_embedding is not None:
                    cos_d = _cosine_distance(ghost.ema_embedding, cand.ema_embedding, bg_mean)
                    if cos_d > cos_limit:
                        continue

                if dt_eff <= 3.0:
                    fwd_err = float(np.linalg.norm(c_xy - (ghost.last_xy + ghost.last_vel * dt_eff)))
                    rev_err = float(np.linalg.norm(ghost.last_xy - (c_xy - c_vel * dt_eff)))
                    kin_cost = 0.5 * dist_m + 0.5 * (0.5 * (fwd_err + rev_err))
                    app_cost = 4.5 * cos_d if cos_d is not None else 0.0
                    costs[r, c] = kin_cost + app_cost + 0.15 * dt_eff
                else:
                    # Long gap: appearance dominates; distance acts as soft tie-breaker
                    app_cost = 8.0 * cos_d if cos_d is not None else 2.5
                    costs[r, c] = 0.12 * dist_m + app_cost + 0.05 * dt_eff

        valid = np.isfinite(costs)
        if not valid.any():
            return {}
        penalty = 1000.0 * (min(n_c, n_g) + 1)
        rows, cols = linear_sum_assignment(np.where(valid, costs, penalty))
        matched: dict[int, int] = {}
        for r, c in zip(rows, cols):
            if valid[r, c]:
                matched[candidates[r].global_id] = ghost_list[c].global_id
        return matched


def _pair_cost_3d(track: _Track3D, pred_xy: np.ndarray, pred_vel: np.ndarray,
                  pred_cov: np.ndarray, det: Detection3D, geometry,
                  dt: float, *, max_speed_m_s: float, base_gate_m: float,
                  reid_weight: float = 2.4, reid_max_cos_dist: float = 0.52,
                  bg_mean: np.ndarray | None = None):
    delta = det.xy_m - pred_xy
    dist_m = float(np.linalg.norm(delta))
    gate = min(3.5, base_gate_m + max_speed_m_s * dt)
    if not det.is_dual:
        gate *= 0.85
    if dist_m > gate:
        return np.inf

    # Optional 3D appearance / ReID matching (3D BoT-SORT / StrongSORT style).
    # Hard-reject only when at least one camera view is unoccluded; during full overlap,
    # keep a soft ReID term (0.5x) to prevent crossing swaps without killing the track.
    reid_term = 0.0
    if reid_weight > 0.0 and track.ema_embedding is not None:
        det_emb = det.fused_embedding()
        if det_emb is not None:
            cos_dist = _cosine_distance(track.ema_embedding, det_emb, bg_mean)
            if det.has_clean_embedding:
                if cos_dist > reid_max_cos_dist and dist_m > 0.25:
                    return np.inf
                reid_term = reid_weight * cos_dist
            else:
                reid_term = 0.5 * reid_weight * cos_dist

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

    return dist_m + 0.15 * float(np.sqrt(max(d2, 0.0))) + dir_pen + px_term + reid_term


def _assign_pass(track_ids, tracks, forecasts, det_indices, detections, geometry,
                 tick_time, *, max_speed_m_s, base_gate_m, min_swap_margin,
                 reid_weight: float = 2.4, reid_max_cos_dist: float = 0.52,
                 bg_mean: np.ndarray | None = None):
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
                reid_weight=reid_weight, reid_max_cos_dist=reid_max_cos_dist,
                bg_mean=bg_mean,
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
    segment_embeddings: dict[tuple[int, int], np.ndarray] | None = None,
    reid_max_cos_dist: float = 0.42,
    bg_mean: np.ndarray | None = None,
):
    """Merge non-overlapping confirmed 3D segments via bidirectional 3D velocity + ReID matching."""
    keys = sorted(confirmed.keys(), key=lambda k: (confirmed[k][0].timestamp_s, k[0]))
    if len(keys) < 2:
        return confirmed, {k[0]: k[0] for k in keys}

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
                    geom_cost = sym_err / limit
                    if segment_embeddings:
                        e_a = segment_embeddings.get(by_gid[ga][-1])
                        e_b = segment_embeddings.get(by_gid[gb][0])
                        if e_a is not None and e_b is not None:
                            cos_d = _cosine_distance(e_a, e_b, bg_mean)
                            if cos_d > reid_max_cos_dist:
                                continue
                            costs[i, j] = 0.65 * geom_cost + 0.35 * (cos_d / max(reid_max_cos_dist, 1e-6))
                            continue
                    costs[i, j] = geom_cost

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


def _predict_track(tr: _Track3D, end_time: float):
    dt = end_time - tr.ukf.timestamp_s
    transition = np.eye(5)
    transition[:2, 2:4] = np.eye(2) * dt
    _, cov = tr.ukf.estimate
    predicted = tr.ukf.copy()
    predicted.predict(end_time)
    return (*predicted.estimate, cov @ transition.T)


def _update_track_step(
    tr: _Track3D,
    det: Detection3D | None,
    forecast,
    frame_index: int,
    end_time: float,
    geometry,
    tick,
    camera_ids: set[str],
    association_config,
    all_tracks: dict[int, _Track3D],
    *,
    reid_ema_alpha: float,
    audit,
    frame_cache: dict,
) -> bool:
    accepted = False
    missing_camera = None
    if det is not None:
        views = sorted(det.views, key=lambda v: v.timestamp_s)
        for v in views:
            tr.raw_keys.append((frame_index, v.camera_id, v.track_id))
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
            tr.missed = 0
            if det.is_dual:
                tr.had_dual = True
            # Occlusion-safe EMA appearance update (freeze during close crossings/overlaps)
            det_emb = det.fused_embedding()
            if det_emb is not None:
                near_other = any(
                    ogid != tr.global_id and float(np.linalg.norm(tr.last_xy - otr.last_xy)) < 1.25
                    for ogid, otr in all_tracks.items()
                )
                is_clean = (not near_other) and all(not v.overlaps for v in det.views)
                if tr.ema_embedding is None:
                    tr.ema_embedding = det_emb.copy()
                elif is_clean:
                    ema = reid_ema_alpha * tr.ema_embedding + (1.0 - reid_ema_alpha) * det_emb
                    n_ema = float(np.linalg.norm(ema))
                    if n_ema > 1e-6:
                        tr.ema_embedding = (ema / n_ema).astype(np.float32)
    if not accepted:
        tr.missed += 1

    tr.ukf.predict(end_time)
    tr.history.append(
        Step(frame_index, end_time, accepted, *tr.ukf.estimate, *forecast, missing_camera)
    )
    return accepted


def track_3d(
    geometry, ticks, association_config, *,
    max_gap_s: float = 0.25,
    ghost_ttl_s: float = 30.0,
    max_ground_dist_m: float = 1.8,
    max_speed_m_s: float = 9.0,
    base_gate_m: float = 0.75,
    min_swap_margin: float = 0.10,
    spawn_exclusion_m: float = 1.0,
    max_players: int = 14,
    confirm_dual_frames: int = 5,
    single_cam_confirm_frames: int = 10,
    stitch_3d: bool = False,
    enable_top_fallback: bool = False,
    enable_jump_3d: bool = False,
    reid_weight: float = 2.4,
    reid_max_cos_dist: float = 0.52,
    reid_ema_alpha: float = 0.90,
    audit=None,
    assignments: dict[tuple[int, str, int], int] | None = None,
):
    """Run direct 3D multi-view tracking with Closed-World 3D Ghost Memory Bank.

    Returns confirmed RTS-smoothed segments keyed by ``(global_id, start_frame)``,
    matching the exact output structure of ``fusion.fuse(...)``.
    """
    camera_ids = set(geometry.models)
    active: dict[int, _Track3D] = {}       # confirmed active roster tracks (positive gid)
    tentative: dict[int, _Track3D] = {}    # unconfirmed candidates (negative temp_id)
    finished_segments: dict[tuple[int, int], list[Step]] = {}
    segment_embeddings: dict[tuple[int, int], np.ndarray] = {}
    raw_assignments: dict[tuple[int, str, int], int] = {}

    bank = GhostMemoryBank(max_players=max_players, ghost_ttl_s=ghost_ttl_s)
    bg_mean: np.ndarray | None = None
    next_gid = 1
    next_temp_id = -1

    def _archive_segment(gid: int, steps: list[Step], emb: np.ndarray | None) -> None:
        if not steps:
            return
        start_f = int(steps[0].frame_index)
        # Ensure unique key if re-activated at same frame (avoid overwriting)
        while (gid, start_f) in finished_segments:
            start_f += 1
        finished_segments[(gid, start_f)] = steps
        if emb is not None:
            segment_embeddings[(gid, start_f)] = emb.copy()

    for frame_index, tick in enumerate(ticks):
        left, right = tick
        timestamps = [v.timestamp_s for views in tick for v in views]
        if not timestamps:
            continue
        end_time = max(timestamps)

        # 1. Per-frame multi-view 2D -> 3D detection clustering.
        frame_cache = {}
        detections = cluster_frame(
            geometry, left, right, association_config,
            max_ground_dist_m=max_ground_dist_m,
            enable_top_fallback=enable_top_fallback,
            enable_jump_3d=enable_jump_3d,
            _cache=frame_cache,
        )

        # Update running pitch-background embedding mean (removes shared turf/lighting cone)
        frame_embs = [e for d in detections if (e := d.fused_embedding()) is not None]
        if len(frame_embs) >= 4:
            f_mean = np.mean(np.stack(frame_embs, axis=0), axis=0).astype(np.float32)
            bg_mean = f_mean if bg_mean is None else (0.95 * bg_mean + 0.05 * f_mean).astype(np.float32)

        # 2. Retire stalled confirmed tracks into GhostMemoryBank (trimming coasting tails).
        for gid in [g for g, tr in active.items() if end_time - tr.last_seen > max_gap_s]:
            tr = active.pop(gid)
            trimmed = bank.move_to_ghost(tr)
            _archive_segment(gid, trimmed, tr.ema_embedding)
            for key in tr.raw_keys:
                if trimmed and key[0] <= trimmed[-1].frame_index:
                    raw_assignments[key] = gid

        # Drop stale tentative candidates that never confirmed.
        tentative_max_gap = min(0.16, max_gap_s)
        for tid in [t for t, tr in tentative.items() if end_time - tr.last_seen > tentative_max_gap]:
            del tentative[tid]

        bank.cleanup(end_time)

        # 3. Predict active & tentative tracks to end_time.
        active_forecasts = {gid: _predict_track(tr, end_time) for gid, tr in active.items()}
        tent_forecasts = {tid: _predict_track(tr, end_time) for tid, tr in tentative.items()}

        # 4a. Match confirmed ACTIVE tracks first (dual-cam detections, then single-cam).
        dual_indices = [i for i, d in enumerate(detections) if d.is_dual]
        single_indices = [i for i, d in enumerate(detections) if not d.is_dual]

        unmatched_active = sorted(active.keys())
        assigned_active = _assign_pass(
            unmatched_active, active, active_forecasts, dual_indices, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
            reid_weight=reid_weight, reid_max_cos_dist=reid_max_cos_dist, bg_mean=bg_mean,
        )
        rem_active = [g for g in unmatched_active if g not in assigned_active]
        assigned_active.update(_assign_pass(
            rem_active, active, active_forecasts, single_indices, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
            reid_weight=reid_weight, reid_max_cos_dist=reid_max_cos_dist, bg_mean=bg_mean,
        ))
        used_dets = set(assigned_active.values())

        # 4b. Match TENTATIVE candidates to remaining unused detections.
        rem_dual = [i for i in dual_indices if i not in used_dets]
        rem_single = [i for i in single_indices if i not in used_dets]
        unmatched_tent = sorted(tentative.keys())
        assigned_tent = _assign_pass(
            unmatched_tent, tentative, tent_forecasts, rem_dual, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
            reid_weight=reid_weight, reid_max_cos_dist=reid_max_cos_dist, bg_mean=bg_mean,
        )
        rem_tent = [t for t in unmatched_tent if t not in assigned_tent]
        assigned_tent.update(_assign_pass(
            rem_tent, tentative, tent_forecasts, rem_single, detections, geometry, end_time,
            max_speed_m_s=max_speed_m_s, base_gate_m=base_gate_m, min_swap_margin=min_swap_margin,
            reid_weight=reid_weight, reid_max_cos_dist=reid_max_cos_dist, bg_mean=bg_mean,
        ))
        used_dets.update(assigned_tent.values())

        # 5. Advance ACTIVE and TENTATIVE tracks.
        for gid, tr in active.items():
            det = detections[assigned_active[gid]] if gid in assigned_active else None
            _update_track_step(
                tr, det, active_forecasts[gid], frame_index, end_time,
                geometry, tick, camera_ids, association_config, active,
                reid_ema_alpha=reid_ema_alpha, audit=audit, frame_cache=frame_cache,
            )

        ready_tids: list[int] = []
        for tid, tr in tentative.items():
            det = detections[assigned_tent[tid]] if tid in assigned_tent else None
            _update_track_step(
                tr, det, tent_forecasts[tid], frame_index, end_time,
                geometry, tick, camera_ids, association_config, active,
                reid_ema_alpha=reid_ema_alpha, audit=audit, frame_cache=frame_cache,
            )
            req = confirm_dual_frames if tr.had_dual else single_cam_confirm_frames
            if tr.hits >= req:
                ready_tids.append(tid)

        # 6. Closed-World Ghost Re-association for newly confirmed tentative tracks.
        if ready_tids:
            # First: if any confirmed track is actively coasting (missed >= 3) right next to a
            # ready tentative candidate, retire it early to GhostMemoryBank so the candidate can
            # seamlessly take over its ID without overlapping tails.
            ready_cands = [tentative[tid] for tid in ready_tids]
            for gid in list(active.keys()):
                atr = active[gid]
                if atr.missed >= 3:
                    trimmed_a = _trim_coasting_tail(atr.history)
                    if trimmed_a:
                        last_a_xy = trimmed_a[-1].state[:2]
                        if any(float(np.linalg.norm(c.history[0].state[:2] - last_a_xy)) < 2.2 for c in ready_cands):
                            tr = active.pop(gid)
                            trimmed = bank.move_to_ghost(tr)
                            _archive_segment(gid, trimmed, tr.ema_embedding)
                            for key in tr.raw_keys:
                                if trimmed and key[0] <= trimmed[-1].frame_index:
                                    raw_assignments[key] = gid

            # Global Hungarian matching against GhostMemoryBank
            ghost_matches = bank.match_candidates(
                ready_cands,
                bg_mean=bg_mean,
                max_speed_m_s=max_speed_m_s,
                reid_max_cos_dist=min(reid_max_cos_dist, 0.48),
                force_closed_world=False,
            )

            # Second pass for closed-world rescue when roster is full and ghosts still exist
            rem_ready = [c for c in ready_cands if c.global_id not in ghost_matches]
            if rem_ready and bank.roster_full and bank.ghosts:
                rescue_matches = bank.match_candidates(
                    rem_ready,
                    bg_mean=bg_mean,
                    max_speed_m_s=max_speed_m_s,
                    reid_max_cos_dist=min(reid_max_cos_dist, 0.48),
                    force_closed_world=True,
                )
                ghost_matches.update(rescue_matches)

            for tid in ready_tids:
                cand = tentative[tid]
                if tid in ghost_matches:
                    tentative.pop(tid)
                    gid = ghost_matches[tid]
                    ghost = bank.ghosts.pop(gid)
                    # Trim any micro-overlapping frames so segment starts strictly after ghost.last_frame
                    cand.history = [s for s in cand.history if s.frame_index > ghost.last_frame]
                    if not cand.history:
                        bank.ghosts[gid] = ghost
                        continue
                    # Preserve established ghost appearance EMA, gently blending candidate clean EMA
                    if ghost.ema_embedding is not None and cand.ema_embedding is not None:
                        blend = 0.80 * ghost.ema_embedding + 0.20 * cand.ema_embedding
                        nb = float(np.linalg.norm(blend))
                        cand.ema_embedding = (blend / nb).astype(np.float32) if nb > 1e-6 else ghost.ema_embedding
                    elif ghost.ema_embedding is not None:
                        cand.ema_embedding = ghost.ema_embedding
                    cand.global_id = gid
                    cand.is_confirmed = True
                    cand.had_dual = cand.had_dual or ghost.had_dual
                    bank.register_confirmed(gid)
                    active[gid] = cand
                elif not bank.roster_full:
                    tentative.pop(tid)
                    gid = next_gid
                    next_gid += 1
                    cand.global_id = gid
                    cand.is_confirmed = True
                    bank.register_confirmed(gid)
                    active[gid] = cand
                elif bank.ghosts and cand.hits < 15:
                    # Roster is full and a ghost exists, but candidate hasn't matched yet
                    # (e.g., still collecting a clean unoccluded embedding); keep tentative briefly.
                    continue
                else:
                    # Roster is completely full and all slots are active (or persistent non-match):
                    # suppress phantom 15th+ track!
                    tentative.pop(tid)

        # 7. Spawn new TENTATIVE candidates from unused detections not sitting on a currently-observed track.
        # Only exclude near tracks that were actually observed recently (missed <= 1), so a stalled
        # coasting track cannot block a fresh detection of the real player who suddenly stopped.
        live_positions = [
            tr.ukf.estimate[0][:2] for tr in active.values() if tr.missed <= 1
        ] + [
            tr.ukf.estimate[0][:2] for tr in tentative.values() if tr.missed <= 1
        ]
        for d_idx, det in enumerate(detections):
            if d_idx in used_dets:
                continue
            if not det.is_dual:
                if _foreground_bottom_occluded(det.views[0]) or (bank.roster_full and not bank.ghosts):
                    continue
            if any(float(np.linalg.norm(det.xy_m - pos)) < spawn_exclusion_m for pos in live_positions):
                continue
            cov = np.diag([1., 1., 9., 9., association_config.height_sigma_m ** 2])
            cov[:2, :2] = det.cov_m
            ukf = PlayerFilter(
                det.timestamp_s,
                [float(det.xy_m[0]), float(det.xy_m[1]), 0.0, 0.0, association_config.height_prior_m],
                cov,
            )
            ukf.predict(end_time)
            tid = next_temp_id
            next_temp_id -= 1
            init_emb = det.fused_embedding()
            init_step = Step(frame_index, end_time, True, *ukf.estimate, None, None, None, None)
            cand = _Track3D(
                global_id=tid,
                ukf=ukf,
                last_seen=det.timestamp_s,
                last_xy=det.xy_m.copy(),
                history=[init_step],
                hits=1,
                missed=0,
                had_dual=det.is_dual,
                ema_embedding=init_emb.copy() if init_emb is not None else None,
                is_confirmed=False,
                raw_keys=[(frame_index, v.camera_id, v.track_id) for v in det.views],
            )
            tentative[tid] = cand
            live_positions.append(det.xy_m)

    # 8. Archive remaining active confirmed tracks (trimming trailing coasting steps).
    for gid, tr in active.items():
        trimmed = _trim_coasting_tail(tr.history)
        _archive_segment(gid, trimmed, tr.ema_embedding)
        for key in tr.raw_keys:
            if trimmed and key[0] <= trimmed[-1].frame_index:
                raw_assignments[key] = gid

    # 9. RTS smooth each confirmed segment.
    confirmed: dict[tuple[int, int], list[Step]] = {}
    confirmed_embs: dict[tuple[int, int], np.ndarray] = {}
    for seg_key, history in finished_segments.items():
        if not history:
            continue
        _smooth(history)
        confirmed[seg_key] = history
        if seg_key in segment_embeddings:
            confirmed_embs[seg_key] = segment_embeddings[seg_key]

    # Optional legacy offline stitching (disabled by default; GhostMemoryBank handles it online).
    gid_remap = {gid: gid for gid, _ in confirmed}
    if stitch_3d and len(confirmed) >= 2:
        confirmed, gid_remap = _stitch_3d_segments(
            confirmed,
            segment_embeddings=confirmed_embs if confirmed_embs else None,
            bg_mean=bg_mean,
        )

    if assignments is not None:
        confirmed_gids = set(gid_remap)
        for key, raw_gid in raw_assignments.items():
            if raw_gid in confirmed_gids:
                assignments[key] = gid_remap[raw_gid]

    return confirmed
