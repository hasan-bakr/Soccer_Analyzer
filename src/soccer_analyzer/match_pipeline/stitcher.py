"""Cross-chunk overlap stitching for player trajectories (Hungarian + cross-fade) and 3D ball."""

from __future__ import annotations

from copy import deepcopy
import math
import numpy as np
from scipy.optimize import linear_sum_assignment

from .chunking import ChunkSpec
from .schema import BallFrame, MatchBundle, PlayerTrack


def _cosine_dist(a: list[float] | None, b: list[float] | None) -> float | None:
    if not a or not b:
        return None
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-8:
        return None
    return float(1.0 - np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def _shift_bundle_to_global(bundle: MatchBundle, spec: ChunkSpec) -> MatchBundle:
    """Shift a chunk's local frame indices and timestamps into global match coordinates if local."""
    shifted = deepcopy(bundle)
    if not shifted.ball:
        return shifted
    # Detect whether chunk is already in global coordinates or starts at 0
    if shifted.ball[0].frame_idx < spec.start_frame - 2:
        df = spec.start_frame
        dt = spec.start_s
        for bf in shifted.ball:
            bf.frame_idx += df
            bf.timestamp_s = round(bf.timestamp_s + dt, 4)
        for tr in shifted.players.values():
            for row in tr.frames:
                row[0] = float(int(row[0]) + df)
                row[1] = round(float(row[1]) + dt, 4)
            for s in tr.appearance_samples:
                s.frame_idx += df
                s.timestamp_s = round(s.timestamp_s + dt, 4)
    return shifted


def _blend_player_overlap(
    left_frames: list[list[float]],
    right_frames: list[list[float]],
    seam_frame: int,
    half_fade_frames: int,
) -> list[list[float]]:
    """Seamlessly stitch two matched player tracks across ``seam_frame`` with linear cross-fade."""
    l_map = {int(r[0]): r for r in left_frames}
    r_map = {int(r[0]): r for r in right_frames}
    all_f = sorted(set(l_map.keys()) | set(r_map.keys()))
    lo = seam_frame - half_fade_frames
    hi = seam_frame + half_fade_frames

    out: list[list[float]] = []
    for f in all_f:
        lr = l_map.get(f)
        rr = r_map.get(f)
        if f < lo:
            if lr is not None:
                out.append(list(lr))
        elif f > hi:
            if rr is not None:
                out.append(list(rr))
        else:
            if lr is not None and rr is not None:
                alpha = (f - lo) / max(hi - lo, 1)
                blended = [
                    float(f),
                    float(lr[1]),
                    (1.0 - alpha) * lr[2] + alpha * rr[2],
                    (1.0 - alpha) * lr[3] + alpha * rr[3],
                    (1.0 - alpha) * lr[4] + alpha * rr[4],
                    (1.0 - alpha) * lr[5] + alpha * rr[5],
                ]
                out.append(blended)
            elif lr is not None and f <= seam_frame:
                out.append(list(lr))
            elif rr is not None and f >= seam_frame:
                out.append(list(rr))
            elif lr is not None:
                out.append(list(lr))
            elif rr is not None:
                out.append(list(rr))
    return out


def stitch_player_chunks(
    chunk_players: list[dict[int, PlayerTrack]],
    specs: list[ChunkSpec],
    *,
    max_overlap_dist_m: float = 0.85,
    crossfade_s: float = 0.40,
) -> dict[int, PlayerTrack]:
    """Stitch player tracks across consecutive overlapped chunks via Hungarian matching + cross-fade."""
    if not chunk_players:
        return {}
    merged: dict[int, PlayerTrack] = deepcopy(chunk_players[0])
    next_gid = (max(merged.keys()) + 1) if merged else 1

    for idx in range(1, len(chunk_players)):
        prev_spec = specs[idx - 1]
        curr_spec = specs[idx]
        seam_frame = prev_spec.core_end_frame
        ov_lo = curr_spec.start_frame
        ov_hi = prev_spec.end_frame
        half_fade = max(1, int(round(crossfade_s * curr_spec.fps)))

        # Active tracks from `merged` that appear in the overlap window [ov_lo, ov_hi]
        left_ids = [
            gid for gid, tr in sorted(merged.items())
            if tr.frames and int(tr.frames[-1][0]) >= ov_lo
        ]
        right_tracks = chunk_players[idx]
        right_ids = sorted(right_tracks.keys())

        matched_right: set[int] = set()
        if left_ids and right_ids:
            inf = 1e6
            cost = np.full((len(left_ids), len(right_ids)), inf, dtype=float)
            left_maps = {
                gid: {int(r[0]): (float(r[2]), float(r[3])) for r in merged[gid].frames if ov_lo <= int(r[0]) <= ov_hi}
                for gid in left_ids
            }
            right_maps = {
                rid: {int(r[0]): (float(r[2]), float(r[3])) for r in right_tracks[rid].frames if ov_lo <= int(r[0]) <= ov_hi}
                for rid in right_ids
            }

            for i, lid in enumerate(left_ids):
                tl = merged[lid]
                lm = left_maps[lid]
                if not lm:
                    continue
                for j, rid in enumerate(right_ids):
                    tr = right_tracks[rid]
                    rm = right_maps[rid]
                    if not rm:
                        continue
                    common = set(lm.keys()) & set(rm.keys())
                    if len(common) < 3:
                        continue
                    dists = [math.hypot(lm[f][0] - rm[f][0], lm[f][1] - rm[f][1]) for f in common]
                    med_d = float(np.median(dists))
                    if med_d > max_overlap_dist_m:
                        continue
                    # Team compatibility penalty
                    team_pen = 0.0
                    if tl.team_id in ("team_a", "team_b") and tr.team_id in ("team_a", "team_b") and tl.team_id != tr.team_id:
                        team_pen = 2.0
                    emb_d = _cosine_dist(tl.embedding, tr.embedding)
                    emb_pen = (0.5 * emb_d) if emb_d is not None else 0.0
                    num_bonus = -0.35 if (tl.jersey_number and tl.jersey_number == tr.jersey_number) else 0.0
                    cost[i, j] = max(0.0, med_d + team_pen + emb_pen + num_bonus)

            rows, cols = linear_sum_assignment(cost)
            for r_i, c_j in zip(rows, cols):
                if cost[r_i, c_j] >= inf * 0.5:
                    continue
                lid = left_ids[r_i]
                rid = right_ids[c_j]
                matched_right.add(rid)
                tl = merged[lid]
                tr = right_tracks[rid]
                tl.frames = _blend_player_overlap(tl.frames, tr.frames, seam_frame, half_fade)
                tl.appearance_samples.extend(tr.appearance_samples)
                tl.glove_votes += tr.glove_votes
                tl.is_goalkeeper = tl.is_goalkeeper or tr.is_goalkeeper
                if tl.jersey_number is None and tr.jersey_number is not None:
                    tl.jersey_number = tr.jersey_number
                    tl.label = f"#{tr.jersey_number}"
                if tl.embedding is not None and tr.embedding is not None:
                    ea = np.asarray(tl.embedding, dtype=float)
                    eb = np.asarray(tr.embedding, dtype=float)
                    comb = ea + eb
                    tl.embedding = (comb / max(float(np.linalg.norm(comb)), 1e-6)).tolist()
                elif tl.embedding is None and tr.embedding is not None:
                    tl.embedding = tr.embedding

        # Any unmatched right tracks that extend beyond seam_frame become new global tracks
        for rid in right_ids:
            if rid in matched_right:
                continue
            tr = deepcopy(right_tracks[rid])
            tr.frames = [row for row in tr.frames if int(row[0]) >= seam_frame]
            if not tr.frames:
                continue
            tr.global_id = next_gid
            if not tr.jersey_number:
                tr.label = f"P{next_gid}"
            merged[next_gid] = tr
            next_gid += 1

    return merged


def stitch_ball_chunks(
    chunk_balls: list[list[BallFrame]],
    specs: list[ChunkSpec],
    *,
    blend_max_dist_m: float = 0.50,
    crossfade_s: float = 0.24,
) -> list[BallFrame]:
    """Stitch 3D ball trajectories across chunk seams, blending when consistent or picking tracked."""
    if not chunk_balls:
        return []
    by_frame: dict[int, BallFrame] = {b.frame_idx: deepcopy(b) for b in chunk_balls[0]}

    for idx in range(1, len(chunk_balls)):
        seam_frame = specs[idx - 1].core_end_frame
        half_fade = max(1, int(round(crossfade_s * specs[idx].fps)))
        lo, hi = seam_frame - half_fade, seam_frame + half_fade
        right_map = {b.frame_idx: b for b in chunk_balls[idx]}

        for f, rb in right_map.items():
            lb = by_frame.get(f)
            if f < lo:
                if lb is None or (not lb.tracked and rb.tracked):
                    by_frame[f] = deepcopy(rb)
            elif f > hi:
                if rb.tracked or lb is None:
                    by_frame[f] = deepcopy(rb)
            else:
                if lb is not None and lb.tracked and rb.tracked:
                    d = math.sqrt((lb.x - rb.x) ** 2 + (lb.y - rb.y) ** 2 + (lb.z - rb.z) ** 2)
                    if d <= blend_max_dist_m:
                        alpha = (f - lo) / max(hi - lo, 1)
                        vx = (1.0 - alpha) * (lb.vx or 0.0) + alpha * (rb.vx or 0.0)
                        vy = (1.0 - alpha) * (lb.vy or 0.0) + alpha * (rb.vy or 0.0)
                        vz = (1.0 - alpha) * (lb.vz or 0.0) + alpha * (rb.vz or 0.0)
                        by_frame[f] = BallFrame(
                            frame_idx=f,
                            timestamp_s=lb.timestamp_s,
                            x=(1.0 - alpha) * lb.x + alpha * rb.x,
                            y=(1.0 - alpha) * lb.y + alpha * rb.y,
                            z=(1.0 - alpha) * lb.z + alpha * rb.z,
                            vx=vx, vy=vy, vz=vz,
                            mode=rb.mode if alpha >= 0.5 else lb.mode,
                            speed_mps=math.sqrt(vx * vx + vy * vy + vz * vz),
                        )
                    else:
                        by_frame[f] = deepcopy(rb if f >= seam_frame else lb)
                elif rb.tracked:
                    by_frame[f] = deepcopy(rb)
                elif lb is None:
                    by_frame[f] = deepcopy(rb)

    return [by_frame[f] for f in sorted(by_frame.keys())]


def stitch_match_chunks(
    chunk_bundles: list[MatchBundle],
    specs: list[ChunkSpec],
) -> MatchBundle:
    """Stitch multiple overlapped 5-minute ``MatchBundle`` chunks into one seamless full-match bundle."""
    if len(chunk_bundles) != len(specs):
        raise ValueError("chunk_bundles and specs must have equal length")
    if not chunk_bundles:
        raise ValueError("chunk_bundles must be non-empty")

    shifted = [_shift_bundle_to_global(b, s) for b, s in zip(chunk_bundles, specs)]
    players = stitch_player_chunks([b.players for b in shifted], specs)
    ball = stitch_ball_chunks([b.ball for b in shifted], specs)

    meta = dict(shifted[0].metadata)
    meta["stitched_chunks"] = len(specs)
    meta["n_frames"] = len(ball)
    meta["duration_s"] = round(specs[-1].core_end_s, 2)
    return MatchBundle(metadata=meta, players=players, ball=ball)
