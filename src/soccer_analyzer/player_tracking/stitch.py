"""Offline bidirectional (forward + reverse) stitching of fragmented local tracklets."""

from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment


def _foot(box):
    return np.array([(box[0] + box[2]) / 2.0, box[3]], dtype=float)


def _center(box):
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0], dtype=float)


def _height(box):
    return float(box[3] - box[1])


def _endpoint_state(samples, *, at_end: bool, window: int = 5):
    """Estimate position and velocity at the start or end of a tracklet."""
    chunk = samples[-window:] if at_end else samples[:window]
    times = np.array([t for t, _ in chunk], dtype=float)
    positions = np.array([p for _, p in chunk], dtype=float)
    pos = positions[-1] if at_end else positions[0]
    t_ref = times[-1] if at_end else times[0]
    if len(chunk) < 2 or times[-1] - times[0] < 1e-6:
        return t_ref, pos, np.zeros(2, dtype=float)
    dt = times - times.mean()
    denom = float(np.dot(dt, dt))
    if denom < 1e-9:
        return t_ref, pos, np.zeros(2, dtype=float)
    vel = (dt[:, None] * (positions - positions.mean(axis=0))).sum(axis=0) / denom
    return t_ref, pos, vel


def _stitch_pass(tracklets, *, max_gap_s, max_speed, base_tol, min_height_ratio, min_margin):
    ids = sorted(tracklets)
    if len(ids) < 2:
        return {}
    end_states = {tid: _endpoint_state(tracklets[tid]["pts"], at_end=True) for tid in ids}
    start_states = {tid: _endpoint_state(tracklets[tid]["pts"], at_end=False) for tid in ids}

    n = len(ids)
    costs = np.full((n, n), np.inf)
    for i, a in enumerate(ids):
        t_a, p_a, v_a = end_states[a]
        h_a = tracklets[a]["end_h"]
        for j, b in enumerate(ids):
            if a == b:
                continue
            t_b, p_b, v_b = start_states[b]
            dt = t_b - t_a
            if dt <= 0 or dt > max_gap_s:
                continue
            h_b = tracklets[b]["start_h"]
            if min(h_a, h_b) / max(h_a, h_b, 1e-6) < min_height_ratio:
                continue
            # Forward prediction from A's end to B's start + Reverse prediction from B's start to A's end.
            fwd_pred = p_a + v_a * dt
            rev_pred = p_b - v_b * dt
            fwd_err = float(np.linalg.norm(p_b - fwd_pred))
            rev_err = float(np.linalg.norm(p_a - rev_pred))
            sym_err = 0.5 * (fwd_err + rev_err)
            limit = base_tol + max_speed * dt
            if sym_err <= limit and max(fwd_err, rev_err) <= 1.5 * limit:
                costs[i, j] = sym_err / limit

    valid = np.isfinite(costs) & (costs <= 1.0)
    if not valid.any():
        return {}
    penalty = 10.0 * n
    rows, cols = linear_sum_assignment(np.where(valid, costs, penalty))
    merges = {}
    for i, j in zip(rows, cols):
        if not valid[i, j]:
            continue
        c = costs[i, j]
        # Require clear margin over any competing continuation or predecessor.
        row_others = [costs[i, k] for k in range(n) if k != j and np.isfinite(costs[i, k])]
        col_others = [costs[k, j] for k in range(n) if k != i and np.isfinite(costs[k, j])]
        if any(o - c < min_margin for o in (*row_others, *col_others)):
            continue
        merges[ids[j]] = ids[i]
    return merges


def stitch_local_records(
    records, *, ground_project=None, max_gap_s: float = 0.8,
    max_speed_m_s: float = 7.5, base_tol_m: float = 0.45,
    max_speed_px_s: float = 450.0, base_tol_px: float = 35.0,
    min_height_ratio: float = 0.72, min_margin: float = 0.15,
):
    """Return a remap dict {old_track_id: canonical_track_id} via bidirectional stitching."""
    raw = defaultdict(list)
    for rec in records:
        t = rec["timestamp_s"]
        for p in rec["players"]:
            if not p.get("observed", True):
                continue
            box = p["bbox_xyxy_px"]
            if ground_project is not None:
                try:
                    pt = np.asarray(ground_project(tuple(_foot(box))), dtype=float)
                except ValueError:
                    continue
                if not np.isfinite(pt).all():
                    continue
            else:
                pt = _center(box)
            raw[p["track_id"]].append((t, pt, _height(box)))

    if not raw:
        return {}

    remap = {tid: tid for tid in raw}
    max_speed = max_speed_m_s if ground_project is not None else max_speed_px_s
    base_tol = base_tol_m if ground_project is not None else base_tol_px

    while True:
        # Build current canonical tracklets
        grouped = defaultdict(list)
        for tid, items in raw.items():
            grouped[remap[tid]].extend(items)
        tracklets = {}
        for cid, items in grouped.items():
            items.sort(key=lambda x: x[0])
            tracklets[cid] = {
                "pts": [(t, pt) for t, pt, _ in items],
                "start_h": items[0][2],
                "end_h": items[-1][2],
            }
        merges = _stitch_pass(
            tracklets, max_gap_s=max_gap_s, max_speed=max_speed,
            base_tol=base_tol, min_height_ratio=min_height_ratio, min_margin=min_margin,
        )
        if not merges:
            break
        # Resolve transitive chains A <- B <- C
        def root(tid):
            while tid in merges:
                tid = merges[tid]
            return tid
        for orig_tid in remap:
            remap[orig_tid] = root(remap[orig_tid])
    return remap
