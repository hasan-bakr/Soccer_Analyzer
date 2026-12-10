"""Per-frame multi-view 2D-to-3D player detection clustering (Track-in-3D stage 1)."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import View, _cached_ray, _point, _project, _ray, _triangulated_height, pair_cost
from .continuous import _foreground_bottom_occluded
from .merged_boxes import remove_merged_boxes
from .posture import Measurement

_GROUND_MEASUREMENT = Measurement(None, True, False, ("u_c", "v_bot"), False)


def _boxes_intersect(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def views_from_raw_boxes(
    camera_id: str,
    timestamp_s: float,
    boxes_xyxy,
    *,
    scores=None,
    embeddings=None,
    min_score: float = 0.22,
    apply_merged_filter: bool = True,
    project=None,
    other_ground=(),
) -> list[View]:
    """Build Track-in-3D View objects directly from raw YOLO boxes, skipping LocalPlayerTracker."""
    emb_list = list(embeddings) if embeddings is not None else [None] * len(boxes_xyxy)
    if scores is not None:
        filtered = [
            {"box": tuple(float(v) for v in box), "confidence": float(score), "embedding": emb}
            for box, score, emb in zip(boxes_xyxy, scores, emb_list)
            if float(score) >= min_score
        ]
    else:
        filtered = [
            {"box": tuple(float(v) for v in box), "confidence": 1.0, "embedding": emb}
            for box, emb in zip(boxes_xyxy, emb_list)
        ]
    if apply_merged_filter and len(filtered) >= 2:
        filtered = remove_merged_boxes(filtered, project=project, other_ground=other_ground)
    boxes = [d["box"] for d in filtered]
    embs = [d.get("embedding") for d in filtered]
    views: list[View] = []
    for idx, (box, emb) in enumerate(zip(boxes, embs)):
        overlaps = any(_boxes_intersect(box, other) for j, other in enumerate(boxes) if j != idx)
        fg_occs = tuple(other for j, other in enumerate(boxes) if j != idx and other[3] > box[3])
        norm_emb = None
        if emb is not None:
            arr = np.asarray(emb, dtype=np.float32).ravel()
            n = float(np.linalg.norm(arr))
            if n > 1e-6:
                norm_emb = arr / n
        views.append(View(
            camera_id=camera_id,
            track_id=idx + 1,
            timestamp_s=timestamp_s,
            bbox_xyxy_px=box,
            measurement=_GROUND_MEASUREMENT,
            overlaps=overlaps,
            foreground_occluders=fg_occs,
            embedding=norm_emb,
        ))
    return views


@dataclass(frozen=True)
class Detection3D:
    timestamp_s: float
    xy_m: np.ndarray
    cov_m: np.ndarray
    views: tuple[View, ...]
    stereo_cost: float | None = None
    ground_dist_m: float | None = None
    jump_height_m: float | None = None
    top_fallback_cam: str | None = None

    @property
    def is_dual(self) -> bool:
        return len(self.views) == 2

    @property
    def has_clean_embedding(self) -> bool:
        return any(v.embedding is not None and not v.overlaps for v in self.views)

    def fused_embedding(self, *, clean_only: bool = False) -> np.ndarray | None:
        """Fuse L2-normalized appearance embeddings across camera views (preferring unoccluded views)."""
        clean = [v.embedding for v in self.views if v.embedding is not None and not v.overlaps]
        if clean_only:
            embs = clean
        else:
            embs = clean if clean else [v.embedding for v in self.views if v.embedding is not None]
        if not embs:
            return None
        if len(embs) == 1:
            e = np.asarray(embs[0], dtype=np.float32)
        else:
            e = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        n = float(np.linalg.norm(e))
        return e / n if n > 1e-6 else None


def _fuse_ground(xy_a, cov_a, xy_b, cov_b):
    inv_a = np.linalg.inv(cov_a)
    inv_b = np.linalg.inv(cov_b)
    cov = np.linalg.inv(inv_a + inv_b)
    xy = cov @ (inv_a @ xy_a + inv_b @ xy_b)
    return xy, cov


def _triangulate_3d_point(geometry, va, vb, *, _cache=None):
    """Return (midpoint_xyz, height_m, ray_gap_m) of two bottom rays, or None."""
    a, u = _cached_ray(geometry, va, False, _cache)
    b, v = _cached_ray(geometry, vb, False, _cache)
    d = b - a
    c = float(np.dot(u, v))
    denom = 1.0 - c * c
    if denom < 1e-10:
        return None
    du = float(np.dot(u, d))
    dv = float(np.dot(v, d))
    s = (du - c * dv) / denom
    t = (c * du - dv) / denom
    if s <= 0 or t <= 0:
        return None
    p1 = a + s * u
    p2 = b + t * v
    mid = 0.5 * (p1 + p2)
    return mid, geometry.world_z_to_height(mid[2]), float(np.linalg.norm(p1 - p2))


def _is_far_camera_phantom(geometry, view, xy, dual_xys, *, margin_m=3.0, near_dual_m=1.25):
    """Return True if a leftover single-camera view is a far-camera duplicate near a dual detection."""
    if not dual_xys or len(geometry.models) != 2:
        return False
    other_cam = next((c for c in geometry.models if c != view.camera_id), None)
    if other_cam is None:
        return False
    pt3 = np.array([xy[0], xy[1], 0.0], dtype=float)
    d_self = float(np.linalg.norm(pt3 - geometry.models[view.camera_id].camera_center_world))
    d_other = float(np.linalg.norm(pt3 - geometry.models[other_cam].camera_center_world))
    if d_self <= d_other + margin_m:
        return False
    reproj = geometry.reproject_point(other_cam, tuple(pt3))
    if not np.isfinite(reproj).all():
        return False
    return any(float(np.linalg.norm(xy - dxy)) <= near_dual_m for dxy in dual_xys)


def cluster_frame(
    geometry, left_views, right_views, config, *,
    max_ground_dist_m: float | None = None,
    enable_top_fallback: bool = False,
    enable_jump_3d: bool = False,
    jump_height_range_m: tuple[float, float] = (0.25, 1.20),
    jump_max_ray_gap_m: float = 0.45,
    _cache: dict | None = None,
):
    """Cluster one synchronized frame's two-camera 2D views into 3D ground detections.

    Ignores local track IDs completely; relies purely on calibrated multi-view geometry.
    """
    cache = {} if _cache is None else _cache
    left_proj = {}
    for i, view in enumerate(left_views):
        try:
            left_proj[i] = _project(geometry, view, False, config, _cache=cache)
        except (ValueError, np.linalg.LinAlgError):
            continue

    right_proj = {}
    for j, view in enumerate(right_views):
        try:
            right_proj[j] = _project(geometry, view, False, config, _cache=cache)
        except (ValueError, np.linalg.LinAlgError):
            continue

    detections: list[Detection3D] = []
    matched_left: set[int] = set()
    matched_right: set[int] = set()
    dual_xys: list[np.ndarray] = []

    if left_proj and right_proj:
        l_indices = sorted(left_proj)
        r_indices = sorted(right_proj)
        costs = np.full((len(l_indices), len(r_indices)), np.inf)
        dists = np.full((len(l_indices), len(r_indices)), np.inf)
        for r_pos, i in enumerate(l_indices):
            xy_a, _ = left_proj[i]
            for c_pos, j in enumerate(r_indices):
                xy_b, _ = right_proj[j]
                d_m = float(np.linalg.norm(xy_a - xy_b))
                if max_ground_dist_m is not None and d_m > max_ground_dist_m:
                    continue
                c = pair_cost(geometry, left_views[i], right_views[j], config, _cache=cache)
                if np.isfinite(c) and c <= config.max_cost:
                    costs[r_pos, c_pos] = c
                    dists[r_pos, c_pos] = d_m

        valid = np.isfinite(costs) & (costs <= config.max_cost)
        if valid.any():
            penalty = (config.max_cost + 1.0) * (min(costs.shape) + 1)
            rows, cols = linear_sum_assignment(np.where(valid, costs, penalty))
            for r_pos, c_pos in zip(rows, cols):
                if not valid[r_pos, c_pos]:
                    continue
                i, j = l_indices[r_pos], r_indices[c_pos]
                matched_left.add(i)
                matched_right.add(j)
                va, vb = left_views[i], right_views[j]
                xy_a, cov_a = left_proj[i]
                xy_b, cov_b = right_proj[j]
                xy, cov = _fuse_ground(xy_a, cov_a, xy_b, cov_b)
                jump_h = None
                if enable_jump_3d and not _foreground_bottom_occluded(va) and not _foreground_bottom_occluded(vb):
                    tri = _triangulate_3d_point(geometry, va, vb, _cache=cache)
                    if tri is not None:
                        mid, zh, gap = tri
                        if jump_height_range_m[0] <= zh <= jump_height_range_m[1] and gap <= jump_max_ray_gap_m:
                            xy = mid[:2].copy()
                            jump_h = float(zh)
                dual_xys.append(xy)
                detections.append(Detection3D(
                    timestamp_s=max(va.timestamp_s, vb.timestamp_s),
                    xy_m=xy,
                    cov_m=cov,
                    views=(va, vb),
                    stereo_cost=float(costs[r_pos, c_pos]),
                    ground_dist_m=float(dists[r_pos, c_pos]),
                    jump_height_m=jump_h,
                ))

        # Experimental pass B: Jump-elevated pairs whose Z_bot exceeded ground_height_tolerance_m (0.45m).
        if enable_jump_3d:
            rem_l = [i for i in l_indices if i not in matched_left and not _foreground_bottom_occluded(left_views[i])]
            rem_r = [j for j in r_indices if j not in matched_right and not _foreground_bottom_occluded(right_views[j])]
            if rem_l and rem_r:
                j_costs = np.full((len(rem_l), len(rem_r)), np.inf)
                j_meta = {}
                for r_pos, i in enumerate(rem_l):
                    for c_pos, j in enumerate(rem_r):
                        va, vb = left_views[i], right_views[j]
                        if abs(va.timestamp_s - vb.timestamp_s) > config.sync_tolerance_s:
                            continue
                        tri = _triangulate_3d_point(geometry, va, vb, _cache=cache)
                        if tri is None:
                            continue
                        mid, zh, gap = tri
                        if not (jump_height_range_m[0] <= zh <= jump_height_range_m[1] and gap <= jump_max_ray_gap_m):
                            continue
                        zt = _triangulated_height(geometry, va, vb, True, _cache=cache)
                        if zt is not None and not (1.40 <= zt <= 2.90):
                            continue
                        j_costs[r_pos, c_pos] = gap
                        j_meta[(r_pos, c_pos)] = (mid[:2].copy(), float(zh))
                j_valid = np.isfinite(j_costs)
                if j_valid.any():
                    pen = 10.0 * (min(j_costs.shape) + 1)
                    rows, cols = linear_sum_assignment(np.where(j_valid, j_costs, pen))
                    for r_pos, c_pos in zip(rows, cols):
                        if not j_valid[r_pos, c_pos]:
                            continue
                        i, j = rem_l[r_pos], rem_r[c_pos]
                        matched_left.add(i)
                        matched_right.add(j)
                        va, vb = left_views[i], right_views[j]
                        xy, zh = j_meta[(r_pos, c_pos)]
                        _, cov_a = left_proj[i]
                        _, cov_b = right_proj[j]
                        _, cov = _fuse_ground(xy, cov_a, xy, cov_b)
                        dual_xys.append(xy)
                        detections.append(Detection3D(
                            timestamp_s=max(va.timestamp_s, vb.timestamp_s),
                            xy_m=xy,
                            cov_m=cov,
                            views=(va, vb),
                            stereo_cost=float(j_costs[r_pos, c_pos]),
                            ground_dist_m=0.0,
                            jump_height_m=zh,
                        ))

        # Experimental pass C: Top-ray fallback when exactly one camera has an occluded foot.
        if enable_top_fallback:
            rem_l = [i for i in l_indices if i not in matched_left]
            rem_r = [j for j in r_indices if j not in matched_right]
            if rem_l and rem_r:
                t_costs = np.full((len(rem_l), len(rem_r)), np.inf)
                t_meta = {}
                floor_cov = (np.eye(2) * (config.ground_sigma_floor_m ** 2)
                             if config.ground_sigma_floor_m > 0 else np.zeros((2, 2)))
                for r_pos, i in enumerate(rem_l):
                    for c_pos, j in enumerate(rem_r):
                        va, vb = left_views[i], right_views[j]
                        if abs(va.timestamp_s - vb.timestamp_s) > config.sync_tolerance_s:
                            continue
                        occ_a = _foreground_bottom_occluded(va)
                        occ_b = _foreground_bottom_occluded(vb)
                        if occ_a == occ_b:
                            continue
                        # Verify head triangulation height is plausible for a player.
                        try:
                            zt = _triangulated_height(geometry, va, vb, True, _cache=cache)
                        except ValueError:
                            continue
                        if zt is not None and not (1.15 <= zt <= 2.35):
                            continue
                        occ_v, clean_v = (va, vb) if occ_a else (vb, va)
                        try:
                            xy_top, cov_top = _project(geometry, occ_v, True, config, _cache=cache)
                            xy_clean, cov_clean = _project(geometry, clean_v, False, config, _cache=cache)
                            delta = xy_top - xy_clean
                            d_m = float(np.linalg.norm(delta))
                            if max_ground_dist_m is not None and d_m > max_ground_dist_m:
                                continue
                            c = float(delta @ np.linalg.solve(cov_top + cov_clean + floor_cov, delta))
                        except (ValueError, np.linalg.LinAlgError):
                            continue
                        if np.isfinite(c) and c <= config.max_cost:
                            t_costs[r_pos, c_pos] = c
                            t_meta[(r_pos, c_pos)] = (xy_clean, cov_clean, d_m, occ_v.camera_id)
                t_valid = np.isfinite(t_costs) & (t_costs <= config.max_cost)
                if t_valid.any():
                    pen = (config.max_cost + 1.0) * (min(t_costs.shape) + 1)
                    rows, cols = linear_sum_assignment(np.where(t_valid, t_costs, pen))
                    for r_pos, c_pos in zip(rows, cols):
                        if not t_valid[r_pos, c_pos]:
                            continue
                        i, j = rem_l[r_pos], rem_r[c_pos]
                        matched_left.add(i)
                        matched_right.add(j)
                        va, vb = left_views[i], right_views[j]
                        xy_clean, cov_clean, d_m, occ_cam = t_meta[(r_pos, c_pos)]
                        dual_xys.append(xy_clean)
                        detections.append(Detection3D(
                            timestamp_s=max(va.timestamp_s, vb.timestamp_s),
                            xy_m=xy_clean,
                            cov_m=cov_clean,
                            views=(va, vb),
                            stereo_cost=float(t_costs[r_pos, c_pos]),
                            ground_dist_m=d_m,
                            top_fallback_cam=occ_cam,
                        ))

    for i, (xy, cov) in left_proj.items():
        if i not in matched_left:
            v = left_views[i]
            if not _is_far_camera_phantom(geometry, v, xy, dual_xys):
                detections.append(Detection3D(v.timestamp_s, xy, cov, (v,)))
    for j, (xy, cov) in right_proj.items():
        if j not in matched_right:
            v = right_views[j]
            if not _is_far_camera_phantom(geometry, v, xy, dual_xys):
                detections.append(Detection3D(v.timestamp_s, xy, cov, (v,)))

    return detections
