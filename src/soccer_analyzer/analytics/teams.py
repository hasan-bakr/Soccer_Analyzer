"""Team clustering (SigLIP / VLM bib color / CIE-LAB), glove-first GK locking, and Re-ID track merge."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..match_pipeline.appearance import aggregate_track_lab, lab_distance
from ..match_pipeline.schema import PitchGeometry, PlayerTrack


def _weighted_kmeans_2(
    points: np.ndarray,
    weights: np.ndarray,
    *,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic weighted 2-means with farthest-pair initialization."""
    n = len(points)
    if n == 1:
        return np.array([0], dtype=int), np.vstack([points[0], points[0]])

    dists = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(dists)), dists.shape)
    c0 = points[i0].copy()
    c1 = points[i1].copy()

    labels = np.zeros(n, dtype=int)
    for it in range(max_iter):
        d0 = np.linalg.norm(points - c0[None, :], axis=1)
        d1 = np.linalg.norm(points - c1[None, :], axis=1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels) and it > 0:
            break
        labels = new_labels
        for k, prev in ((0, c0), (1, c1)):
            mask = labels == k
            if np.any(mask):
                center = np.average(points[mask], axis=0, weights=weights[mask])
                if k == 0:
                    c0 = center
                else:
                    c1 = center
            elif k == 0:
                c0 = prev
            else:
                c1 = prev

    if tuple(c1[:3].tolist()) < tuple(c0[:3].tolist()):
        c0, c1 = c1, c0
        labels = 1 - labels
    return labels, np.vstack([c0, c1])


def assign_goalkeepers(
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
    *,
    min_frames: int = 20,
    box_fraction_thresh: float = 0.50,
    max_x_std: float = 4.5,
) -> dict[str, int]:
    """Identify ``gk_left`` and ``gk_right`` using VLM glove votes first, then spatial fallback."""
    y_lo = pitch.penalty_y_bounds[0] - 2.5
    y_hi = pitch.penalty_y_bounds[1] + 2.5
    left_x_lim = pitch.left_penalty_x_max + 1.5
    right_x_lim = pitch.right_penalty_x_min - 1.5
    lg_x, lg_y = pitch.left_goal.x_mean, pitch.left_goal.y_center
    rg_x, rg_y = pitch.right_goal.x_mean, pitch.right_goal.y_center

    left_glove_cands: list[tuple[int, float, int]] = []
    right_glove_cands: list[tuple[int, float, int]] = []
    left_spatial_best: tuple[float, int] | None = None
    right_spatial_best: tuple[float, int] | None = None

    for gid, track in players.items():
        if len(track.frames) < min_frames:
            continue
        arr = np.asarray(track.frames, dtype=float)
        xs = arr[:, 2]
        ys = arr[:, 3]
        d_left = float(np.mean(np.hypot(xs - lg_x, ys - lg_y)))
        d_right = float(np.mean(np.hypot(xs - rg_x, ys - rg_y)))

        # 1. Glove-vote priority (assign to closer goal)
        if track.glove_votes > 0:
            if d_left <= d_right:
                left_glove_cands.append((track.glove_votes, -d_left, gid))
            else:
                right_glove_cands.append((track.glove_votes, -d_right, gid))

        # 2. Spatial confinement fallback (when gloves are camouflaged or absent)
        x_std = float(np.std(xs))
        if x_std <= max_x_std:
            y_ok = (ys >= y_lo) & (ys <= y_hi)
            dur_w = min(1.0, len(track.frames) / 150.0)
            left_frac = float(np.mean((xs <= left_x_lim) & y_ok))
            if left_frac >= box_fraction_thresh:
                sc = left_frac * dur_w - 0.04 * d_left
                if left_spatial_best is None or sc > left_spatial_best[0]:
                    left_spatial_best = (sc, gid)

            right_frac = float(np.mean((xs >= right_x_lim) & y_ok))
            if right_frac >= box_fraction_thresh:
                sc = right_frac * dur_w - 0.04 * d_right
                if right_spatial_best is None or sc > right_spatial_best[0]:
                    right_spatial_best = (sc, gid)

    result: dict[str, int] = {}
    if left_glove_cands:
        left_glove_cands.sort(reverse=True)
        result["gk_left"] = left_glove_cands[0][2]
    elif left_spatial_best is not None:
        result["gk_left"] = left_spatial_best[1]

    if right_glove_cands:
        right_glove_cands.sort(reverse=True)
        cand = right_glove_cands[0][2]
        if cand != result.get("gk_left"):
            result["gk_right"] = cand
    elif right_spatial_best is not None and right_spatial_best[1] != result.get("gk_left"):
        result["gk_right"] = right_spatial_best[1]

    for tr in players.values():
        tr.is_goalkeeper = False
    for role, gid in result.items():
        players[gid].is_goalkeeper = True
        if players[gid].team_id == "unknown":
            players[gid].team_id = role
    return result


def _canonical_color_family(raw: str | None) -> str | None:
    """Group shade variations (e.g. 'light blue', 'cyan', 'sky blue' -> 'blue'; 'red', 'orange' -> 'red')."""
    if not raw:
        return None
    s = raw.strip().lower()
    if any(k in s for k in ("blue", "cyan", "teal", "turquoise", "aqua", "navy")):
        return "blue"
    if any(k in s for k in ("red", "crimson", "maroon", "orange", "coral", "pink", "burgundy")):
        return "red"
    if any(k in s for k in ("yellow", "gold", "lime", "neon")):
        return "yellow"
    if any(k in s for k in ("white", "grey", "gray", "silver")):
        return "white"
    if "green" in s:
        return "green"
    if any(k in s for k in ("black", "dark")):
        return "black"
    return s


def discover_dominant_team_colors(players: dict[int, PlayerTrack]) -> tuple[str, str] | None:
    """Discover the 2 dominant jersey/bib color families from Qwen VLM observations."""
    fam_counts: Counter[str] = Counter()
    for tr in players.values():
        fam = _canonical_color_family(tr.bib_color)
        if fam:
            fam_counts[fam] += max(len(tr.frames), 1)
    top_fams = [f for f, _ in fam_counts.most_common(2)]
    if len(top_fams) < 2:
        return None
    if "blue" in top_fams and "red" in top_fams:
        return ("blue", "red")
    top_fams.sort()
    return (top_fams[0], top_fams[1])


def split_team_swaps(
    players: dict[int, PlayerTrack],
    per_crop_scores: dict[int, list[tuple[int, float, np.ndarray | None]]],
    *,
    conf_margin: float = 0.20,
    min_run: int = 2,
    edge_strong_margin: float = 0.32,
    min_segment_frames: int = 20,
) -> tuple[dict[int, PlayerTrack], dict[int, tuple[float, float]]]:
    """Detect and split Track-in-3D ID swaps where a track flips team color mid-trajectory.

    Inspects each track's time-ordered ``(frame_idx, prob_team_a, emb)`` samples. Whenever a
    confident run of Team A transitions to a confident run of Team B (or vice versa), the
    track is split at the midpoint frame into pure single-team sub-tracks with their own
    mean embeddings and zero-shot team probabilities.
    """
    next_gid = (max(players.keys()) + 1) if players else 1
    out_players: dict[int, PlayerTrack] = {}
    out_zs_probs: dict[int, tuple[float, float]] = {}

    for gid, tr in sorted(players.items()):
        samples = sorted(per_crop_scores.get(gid, []), key=lambda x: x[0])
        # Build confident binary label sequence: (frame_idx, label 'A'/'B', prob_a)
        confident: list[tuple[int, str, float]] = []
        for fidx, pa, _emb in samples:
            if pa >= 0.5 + conf_margin:
                confident.append((fidx, "A", pa))
            elif pa <= 0.5 - conf_margin:
                confident.append((fidx, "B", pa))

        # Compress into contiguous runs: [(label, first_frame, last_frame, count, max_dev)]
        runs: list[tuple[str, int, int, int, float]] = []
        for fidx, lbl, pa in confident:
            dev = abs(pa - 0.5)
            if runs and runs[-1][0] == lbl:
                p_lbl, f0, _f1, cnt, mdev = runs[-1]
                runs[-1] = (p_lbl, f0, fidx, cnt + 1, max(mdev, dev))
            else:
                runs.append((lbl, fidx, fidx, 1, dev))

        # Keep runs with >= min_run samples, OR a very strong edge run (handles early/late swaps)
        valid_runs: list[tuple[str, int, int]] = []
        for idx_r, (lbl, f0, f1, cnt, mdev) in enumerate(runs):
            is_edge = (idx_r == 0 or idx_r == len(runs) - 1)
            if cnt >= min_run or (is_edge and mdev >= edge_strong_margin):
                if valid_runs and valid_runs[-1][0] == lbl:
                    valid_runs[-1] = (lbl, valid_runs[-1][1], f1)
                else:
                    valid_runs.append((lbl, f0, f1))

        if len(valid_runs) <= 1:
            out_players[gid] = deepcopy(tr)
            if samples:
                pa_m = float(np.mean([s[1] for s in samples]))
                out_zs_probs[gid] = (pa_m, 1.0 - pa_m)
                embs = [s[2] for s in samples if s[2] is not None]
                if embs:
                    me = np.mean(np.asarray(embs, dtype=float), axis=0)
                    out_players[gid].embedding = (me / max(float(np.linalg.norm(me)), 1e-6)).tolist()
            continue

        # Compute split frames: refine to exact closest-approach crossing frame inside [f_prev, f_next]
        tr_by_f = {int(r[0]): (float(r[2]), float(r[3])) for r in tr.frames}
        other_by_f: dict[int, list[tuple[float, float]]] = {}
        for ogid, otr in players.items():
            if ogid == gid:
                continue
            for r in otr.frames:
                other_by_f.setdefault(int(r[0]), []).append((float(r[2]), float(r[3])))

        split_frames: list[int] = []
        for k in range(len(valid_runs) - 1):
            f_lo_w = valid_runs[k][2]
            f_hi_w = valid_runs[k + 1][1]
            best_f = (f_lo_w + f_hi_w) // 2
            best_d = 2.2  # only snap to crossing if another player passed within 2.2 m
            for f in range(f_lo_w, f_hi_w + 1):
                xy = tr_by_f.get(f)
                others = other_by_f.get(f)
                if xy is None or not others:
                    continue
                d_min = min(float(np.hypot(xy[0] - ox, xy[1] - oy)) for ox, oy in others)
                if d_min < best_d:
                    best_d = d_min
                    best_f = f
            split_frames.append(best_f)
        bounds = [-10**9] + split_frames + [10**9]
        first_sub = True
        for k in range(len(bounds) - 1):
            lo, hi = bounds[k], bounds[k + 1]
            sub_frames = [row for row in tr.frames if lo <= int(row[0]) < hi]
            if len(sub_frames) < min_segment_frames:
                continue
            sub_gid = gid if first_sub else next_gid
            if not first_sub:
                next_gid += 1
            first_sub = False

            sub_samples = [s for s in samples if lo <= s[0] < hi]
            sub_app = [a for a in tr.appearance_samples if lo <= a.frame_idx < hi]
            sub_emb = None
            if sub_samples:
                pa_m = float(np.mean([s[1] for s in sub_samples]))
                out_zs_probs[sub_gid] = (pa_m, 1.0 - pa_m)
                embs = [s[2] for s in sub_samples if s[2] is not None]
                if embs:
                    me = np.mean(np.asarray(embs, dtype=float), axis=0)
                    sub_emb = (me / max(float(np.linalg.norm(me)), 1e-6)).tolist()
            out_players[sub_gid] = PlayerTrack(
                global_id=sub_gid,
                frames=sub_frames,
                team_id="unknown",
                team_confidence=0.0,
                is_goalkeeper=False,
                label=f"P{sub_gid}",
                jersey_number=None,
                bib_color=None,
                glove_votes=0,
                jersey_lab=aggregate_track_lab(sub_app) if sub_app else None,
                embedding=sub_emb,
                appearance_samples=sub_app,
            )

    return out_players, out_zs_probs


def classify_teams(
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
    *,
    min_gk_frames: int = 20,
    siglip_zs_probs: dict[int, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Assign ``team_a`` / ``team_b`` and goalkeeper flags in-place.

    Priority order for team separation:
    1. Ensemble of tight-torso **SigLIP Zero-Shot** (weight 0.50) + **Qwen VLM bib_color**
       (weight 0.30) + **CIE-LAB** (weight 0.20) when the 2 match colors are discovered
    2. SigLIP embeddings 2-means (when VLM bib_color is unavailable)
    3. CIE-LAB torso color 2-means fallback

    Goalkeepers keep ``is_goalkeeper = True`` and belong to the team defending their goal.
    """
    for track in players.values():
        if track.jersey_lab is None and track.appearance_samples:
            track.jersey_lab = aggregate_track_lab(track.appearance_samples)

    gks = assign_goalkeepers(players, pitch, min_frames=min_gk_frames)
    info: dict[str, Any] = {"goalkeepers": gks, "method": "none"}

    # Optional CIE-LAB reference scores for ensemble cross-checking
    lab_scores: dict[int, float] = {}
    lab_ids = [gid for gid, tr in players.items() if tr.jersey_lab is not None]
    if len(lab_ids) >= 2:
        pts_l = np.asarray([players[gid].jersey_lab for gid in lab_ids], dtype=float)
        w_l = np.asarray([min(max(len(players[gid].frames), 1), 500) for gid in lab_ids], dtype=float)
        lbl_l, cen_l = _weighted_kmeans_2(pts_l, w_l)
        for i, gid in enumerate(lab_ids):
            d0 = float(np.linalg.norm(pts_l[i] - cen_l[0]))
            d1 = float(np.linalg.norm(pts_l[i] - cen_l[1]))
            lab_scores[gid] = d1 / max(d0 + d1, 1e-6)  # P(cluster 0)

    dom_colors = discover_dominant_team_colors(players)
    if dom_colors is not None:
        f_a, f_b = dom_colors
        fam_by_gid = {gid: _canonical_color_family(tr.bib_color) for gid, tr in players.items()}

        # Align CIE-LAB cluster 0 with f_a using tracks where Qwen says f_a
        fa_lab = [lab_scores[gid] for gid, fam in fam_by_gid.items() if fam == f_a and gid in lab_scores]
        if fa_lab and float(np.mean(fa_lab)) < 0.5:
            lab_scores = {gid: 1.0 - p for gid, p in lab_scores.items()}

        for gid, tr in players.items():
            score_a = 0.0
            total_w = 0.0
            if siglip_zs_probs and gid in siglip_zs_probs:
                score_a += 0.50 * float(siglip_zs_probs[gid][0])
                total_w += 0.50
            fam = fam_by_gid.get(gid)
            if fam == f_a:
                score_a += 0.30 * 1.0
                total_w += 0.30
            elif fam == f_b:
                score_a += 0.30 * 0.0
                total_w += 0.30
            if gid in lab_scores:
                score_a += 0.20 * lab_scores[gid]
                total_w += 0.20

            if total_w > 0.0:
                p_a = score_a / total_w
                tr.team_id = "team_a" if p_a >= 0.5 else "team_b"
                tr.team_confidence = round(max(p_a, 1.0 - p_a), 3)

        info["method"] = "siglip_zs_qwen_lab_ensemble" if siglip_zs_probs else "vlm_bib_color"
        info["team_colors"] = {"team_a": f_a, "team_b": f_b}
    else:
        # 2. SigLIP embedding clustering (when VLM bib_color is unavailable)
        emb_ids = [gid for gid, tr in players.items() if tr.embedding is not None and len(tr.embedding) > 0]
        if len(emb_ids) >= 2:
            pts = np.asarray([players[gid].embedding for gid in emb_ids], dtype=float)
            norms = np.linalg.norm(pts, axis=1, keepdims=True)
            pts = pts / np.maximum(norms, 1e-6)
            weights = np.asarray([min(max(len(players[gid].frames), 1), 500) for gid in emb_ids], dtype=float)
            labels, centers = _weighted_kmeans_2(pts, weights)
            for idx, gid in enumerate(emb_ids):
                k = int(labels[idx])
                d_own = float(np.linalg.norm(pts[idx] - centers[k]))
                d_other = float(np.linalg.norm(pts[idx] - centers[1 - k]))
                players[gid].team_id = "team_a" if k == 0 else "team_b"
                players[gid].team_confidence = max(0.0, min(1.0, (d_other - d_own) / max(d_other + d_own, 1e-6)))
            info["method"] = "siglip"
        elif len(lab_ids) >= 2:
            # 3. CIE-LAB torso fallback
            for gid in lab_ids:
                p_a = lab_scores[gid]
                players[gid].team_id = "team_a" if p_a >= 0.5 else "team_b"
                players[gid].team_confidence = round(max(p_a, 1.0 - p_a), 3)
            info["method"] = "cie_lab"

    # Ensure goalkeepers belong to the team defending their goal even if wearing a distinct GK kit
    attack_dirs = infer_team_attack_directions(players, pitch)
    if "gk_left" in gks:
        gid = gks["gk_left"]
        players[gid].team_id = "team_a" if attack_dirs.get("team_a", 1) == 1 else "team_b"
        players[gid].team_confidence = 1.0
    if "gk_right" in gks:
        gid = gks["gk_right"]
        players[gid].team_id = "team_a" if attack_dirs.get("team_a", 1) == -1 else "team_b"
        players[gid].team_confidence = 1.0
    info["attack_directions"] = attack_dirs
    return info


def infer_team_attack_directions(
    players: dict[int, PlayerTrack],
    pitch: PitchGeometry,
) -> dict[str, int]:
    """Infer each team's attacking direction (+1 toward right goal, -1 toward left goal)."""
    mean_x: dict[str, list[float]] = {"team_a": [], "team_b": []}
    for tr in players.values():
        if tr.team_id in mean_x and tr.frames:
            mean_x[tr.team_id].extend(float(f[2]) for f in tr.frames)

    ax = float(np.mean(mean_x["team_a"])) if mean_x["team_a"] else pitch.halfway_x - 5.0
    bx = float(np.mean(mean_x["team_b"])) if mean_x["team_b"] else pitch.halfway_x + 5.0
    if ax <= bx:
        return {"team_a": 1, "team_b": -1}
    return {"team_a": -1, "team_b": 1}


def canonical_team(team_id: str, attack_dirs: dict[str, int]) -> str:
    """Resolve ``team_a`` / ``team_b`` / ``gk_left`` / ``gk_right`` to ``team_a`` or ``team_b``."""
    if team_id in ("team_a", "team_b"):
        return team_id
    if team_id == "gk_left":
        return "team_a" if attack_dirs.get("team_a", 1) == 1 else "team_b"
    if team_id == "gk_right":
        return "team_a" if attack_dirs.get("team_a", 1) == -1 else "team_b"
    return "unknown"


def _cosine_distance(
    a: list[float],
    b: list[float],
    bg_mean: np.ndarray | None = None,
) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    if bg_mean is not None and bg_mean.shape == va.shape:
        ca = va - bg_mean
        cb = vb - bg_mean
        na = float(np.linalg.norm(ca))
        nb = float(np.linalg.norm(cb))
        if na > 1e-8 and nb > 1e-8:
            return float(0.5 * (1.0 - np.clip(np.dot(ca / na, cb / nb), -1.0, 1.0)))
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return 1.0
    return float(0.5 * (1.0 - np.clip(np.dot(va, vb) / denom, -1.0, 1.0)))


def merge_fragmented_tracks(
    players: dict[int, PlayerTrack],
    *,
    max_gap_s: float = 4.0,
    max_same_jersey_gap_s: float = 12.0,
    max_speed_mps: float = 7.5,
    max_lab_dist: float = 22.0,
    max_emb_cos_dist: float = 0.42,
) -> dict[int, PlayerTrack]:
    """Merge non-overlapping fragmented tracks using team, kinematics, jersey #, and centered ReID."""
    merged: dict[int, PlayerTrack] = {gid: deepcopy(tr) for gid, tr in players.items() if tr.frames}

    # Compute pitch-background mean embedding across players (removes shared grass/lighting cone)
    all_embs = [
        np.asarray(tr.embedding, dtype=float)
        for tr in merged.values()
        if tr.embedding is not None and len(tr.embedding) > 0
    ]
    bg_mean: np.ndarray | None = None
    if len(all_embs) >= 4:
        norms = [max(float(np.linalg.norm(e)), 1e-8) for e in all_embs]
        bg_mean = np.mean(np.stack([e / n for e, n in zip(all_embs, norms)], axis=0), axis=0)

    while True:
        ids = sorted(merged.keys())
        n = len(ids)
        if n < 2:
            break

        inf = 1e6
        cost = np.full((n, n), inf, dtype=float)
        for i, id_a in enumerate(ids):
            ta = merged[id_a]
            a_end = ta.frames[-1]
            for j, id_b in enumerate(ids):
                if i == j:
                    continue
                tb = merged[id_b]
                b_start = tb.frames[0]
                if int(a_end[0]) >= int(b_start[0]):
                    continue
                dt = float(b_start[1] - a_end[1])
                same_jersey = bool(ta.jersey_number and tb.jersey_number and ta.jersey_number == tb.jersey_number)
                allowed_gap = max_same_jersey_gap_s if same_jersey else max_gap_s
                if dt <= 0.0 or dt > allowed_gap:
                    continue
                if ta.team_id != "unknown" and tb.team_id != "unknown" and ta.team_id != tb.team_id:
                    continue
                if ta.jersey_number and tb.jersey_number and ta.jersey_number != tb.jersey_number:
                    continue

                dist = float(np.hypot(b_start[2] - a_end[2], b_start[3] - a_end[3]))
                if dist > 1.2 + max_speed_mps * dt:
                    continue

                app_pen = 0.0
                if ta.embedding is not None and tb.embedding is not None:
                    cd = _cosine_distance(ta.embedding, tb.embedding, bg_mean)
                    if cd > max_emb_cos_dist:
                        continue
                    app_pen = 10.0 * cd
                elif ta.jersey_lab is not None and tb.jersey_lab is not None:
                    ld = lab_distance(ta.jersey_lab, tb.jersey_lab)
                    if ld > max_lab_dist:
                        continue
                    app_pen = 0.25 * ld

                num_bonus = -1.5 if same_jersey else 0.0
                cost[i, j] = max(0.0, dist + 0.35 * dt + app_pen + num_bonus)

        rows, cols = linear_sum_assignment(cost)
        pairs = [(ids[r], ids[c], float(cost[r, c])) for r, c in zip(rows, cols) if cost[r, c] < inf * 0.5]
        if not pairs:
            break

        pairs.sort(key=lambda x: x[2])
        used: set[int] = set()
        did_merge = False
        for id_a, id_b, _ in pairs:
            if id_a in used or id_b in used:
                continue
            ta = merged[id_a]
            tb = merged.pop(id_b)
            ta.frames.extend(tb.frames)
            ta.frames.sort(key=lambda row: row[0])
            ta.appearance_samples.extend(tb.appearance_samples)
            if ta.appearance_samples:
                ta.jersey_lab = aggregate_track_lab(ta.appearance_samples)
            if ta.embedding is not None and tb.embedding is not None:
                ea = np.asarray(ta.embedding, dtype=float)
                eb = np.asarray(tb.embedding, dtype=float)
                comb = ea + eb
                ta.embedding = (comb / max(float(np.linalg.norm(comb)), 1e-6)).tolist()
            elif ta.embedding is None and tb.embedding is not None:
                ta.embedding = tb.embedding
            ta.glove_votes += tb.glove_votes
            ta.is_goalkeeper = ta.is_goalkeeper or tb.is_goalkeeper
            if ta.jersey_number is None and tb.jersey_number is not None:
                ta.jersey_number = tb.jersey_number
                ta.label = f"#{ta.jersey_number}"
            if ta.team_id == "unknown" and tb.team_id != "unknown":
                ta.team_id = tb.team_id
                ta.team_confidence = tb.team_confidence
            used.add(id_a)
            used.add(id_b)
            did_merge = True
        if not did_merge:
            break

    return merged
