"""Associate time-aligned camera-local player observations in metric space."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .posture import Measurement


@dataclass(frozen=True)
class View:
    camera_id: str
    track_id: int
    timestamp_s: float
    bbox_xyxy_px: tuple[float, float, float, float]
    measurement: Measurement
    overlaps: bool = False
    foreground_occluders: tuple[tuple[float, float, float, float], ...] = ()
    embedding: np.ndarray | None = field(default=None, repr=False, compare=False, hash=False)


@dataclass(frozen=True)
class Config:
    height_prior_m: float
    height_sigma_m: float
    pixel_sigma: float
    sync_tolerance_s: float
    max_cost: float
    ground_height_tolerance_m: float
    standing_height_range_m: tuple[float, float]
    prone_width_sigma_m: float
    ground_sigma_floor_m: float = 0.0
    head_height_range_m: tuple[float, float] | None = None
    min_cost_margin: float = 0.0


def _point(view, top):
    left, upper, right, lower = view.bbox_xyxy_px
    return np.array([(left + right) / 2, upper if top else lower])


def _ray(geometry, view, pixel):
    model = geometry.models[view.camera_id]
    u, v = geometry.undistort_image_point(view.camera_id, pixel)
    r_t = getattr(model, "R_T", model.world_to_cam[:3, :3].T)
    direction = r_t @ np.array([u, v, 1.0])
    return model.camera_center_world, direction / np.linalg.norm(direction)


def _rays_batch(geometry, view, pixels):
    model = geometry.models[view.camera_id]
    if hasattr(geometry, "undistort_image_points"):
        uv = geometry.undistort_image_points(view.camera_id, pixels)
    else:
        uv = np.array([geometry.undistort_image_point(view.camera_id, p) for p in pixels], dtype=float)
    r_mat = getattr(model, "R", model.world_to_cam[:3, :3])
    uv1 = np.empty((len(uv), 3), dtype=float)
    uv1[:, :2] = uv
    uv1[:, 2] = 1.0
    dirs = uv1 @ r_mat
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return model.camera_center_world, dirs


def _cached_ray(geometry, view, top, _cache):
    if _cache is None:
        return _ray(geometry, view, _point(view, top))
    key = ("ray", id(view), top)
    val = _cache.get(key)
    if val is None:
        val = _ray(geometry, view, _point(view, top))
        _cache[key] = val
    return val


def _project(geometry, view, top, config, *, _cache=None):
    if _cache is not None:
        key = ("proj", id(view), top)
        if key in _cache:
            cached = _cache[key]
            if cached is None:
                raise ValueError("Cached invalid projection")
            return cached

    pixel = _point(view, top)
    z = geometry.z_height_sign * config.height_prior_m if top else 0.0
    pts = np.array([
        pixel,
        [pixel[0] + 1.0, pixel[1]],
        [pixel[0] - 1.0, pixel[1]],
        [pixel[0], pixel[1] + 1.0],
        [pixel[0], pixel[1] - 1.0],
    ], dtype=float)
    origin, dirs = _rays_batch(geometry, view, pts)
    if _cache is not None:
        _cache[("ray", id(view), top)] = (origin, dirs[0])

    dz = dirs[:, 2]
    if np.any(np.abs(dz) < 1e-9):
        if _cache is not None:
            _cache[("proj", id(view), top)] = None
        raise ValueError("Parallel ray")
    distances = (z - origin[2]) / dz
    if np.any(distances <= 0):
        if _cache is not None:
            _cache[("proj", id(view), top)] = None
        raise ValueError("Intersection behind camera")
    intersections = origin[:2] + distances[:, None] * dirs[:, :2]
    xy = intersections[0]
    jacobian = np.column_stack((
        (intersections[1] - intersections[2]) * 0.5,
        (intersections[3] - intersections[4]) * 0.5,
    ))
    covariance = config.pixel_sigma**2 * (jacobian @ jacobian.T)
    if top:
        height_slope = dirs[0, :2] / dz[0]
        covariance += config.height_sigma_m**2 * np.outer(height_slope, height_slope)
    elif view.measurement.posture == "PRONE":
        width_direction = jacobian[:, 0] / np.linalg.norm(jacobian[:, 0])
        covariance += config.prone_width_sigma_m**2 * np.outer(width_direction, width_direction)
    result = (xy, covariance)
    if _cache is not None:
        _cache[("proj", id(view), top)] = result
    return result


def _triangulated_height(geometry, first, second, top, *, _cache=None):
    a, u = _cached_ray(geometry, first, top, _cache)
    b, v = _cached_ray(geometry, second, top, _cache)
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
        raise ValueError("Closest points behind camera")
    midpoint_z = 0.5 * (a[2] + s * u[2] + b[2] + t * v[2])
    return geometry.world_z_to_height(midpoint_z)


def pair_cost(geometry, first, second, config, *, _cache=None):
    """Return squared Mahalanobis cost, or infinity for ineligible evidence."""
    if (first.camera_id == second.camera_id
            or abs(first.timestamp_s - second.timestamp_s) > config.sync_tolerance_s):
        return np.inf
    a, b = first.measurement, second.measurement
    if a.has_valid_bot and b.has_valid_bot:
        edges = [(False, False)]
        if a.has_valid_top and b.has_valid_top:
            edges.append((True, True))
    elif a.has_valid_top and b.has_valid_top:
        edges = [(True, True)]
    elif a.has_valid_top and b.has_valid_bot:
        edges = [(True, False)]
    elif a.has_valid_bot and b.has_valid_top:
        edges = [(False, True)]
    else:
        return np.inf

    costs = []
    floor_cov = (np.eye(2) * (config.ground_sigma_floor_m ** 2)
                 if config.ground_sigma_floor_m > 0 else None)
    try:
        for first_top, second_top in edges:
            if first_top == second_top:
                height = _triangulated_height(geometry, first, second, first_top, _cache=_cache)
                low, high = (config.standing_height_range_m if first_top else
                             (-config.ground_height_tolerance_m, config.ground_height_tolerance_m))
                if height is not None and not low <= height <= high:
                    return np.inf
                if not first_top and config.head_height_range_m is not None:
                    head_height = _triangulated_height(geometry, first, second, True, _cache=_cache)
                    h_low, h_high = config.head_height_range_m
                    if head_height is not None and not h_low <= head_height <= h_high:
                        return np.inf
            xy_a, cov_a = _project(geometry, first, first_top, config, _cache=_cache)
            xy_b, cov_b = _project(geometry, second, second_top, config, _cache=_cache)
            delta = xy_a - xy_b
            combined_cov = cov_a + cov_b
            if not first_top and not second_top and floor_cov is not None:
                combined_cov = combined_cov + floor_cov
            costs.append(float(delta @ np.linalg.solve(combined_cov, delta)))
    except (ValueError, np.linalg.LinAlgError):
        return np.inf
    return max(costs)


def _is_ambiguous(costs, matched, pair, margin):
    i, j = pair
    c = costs[i, j]
    matched_rows = {r for r, _ in matched}
    matched_cols = {col for _, col in matched}
    for j2 in range(costs.shape[1]):
        if j2 not in matched_cols and costs[i, j2] - c < margin:
            return True
    for i2 in range(costs.shape[0]):
        if i2 not in matched_rows and costs[i2, j] - c < margin:
            return True
    for i2, j2 in matched:
        if i2 == i and j2 == j:
            continue
        swap_margin = (costs[i, j2] + costs[i2, j]) - (c + costs[i2, j2])
        if swap_margin < margin:
            return True
    return False


def associate(geometry, first_views, second_views, config):
    """Return one-to-one candidate pairs for one fusion tick."""
    if not first_views or not second_views:
        return []
    cache = {}
    costs = np.array([
        [pair_cost(geometry, first, second, config, _cache=cache) for second in second_views]
        for first in first_views
    ])
    valid = np.isfinite(costs) & (costs <= config.max_cost)
    penalty = (config.max_cost + 1) * (min(costs.shape) + 1)
    rows, columns = linear_sum_assignment(np.where(valid, costs, penalty))
    matched = [(int(i), int(j)) for i, j in zip(rows, columns) if valid[i, j]]
    if config.min_cost_margin > 0:
        matched = [pair for pair in matched
                   if not _is_ambiguous(costs, matched, pair, config.min_cost_margin)]
    return [(first_views[i].track_id, second_views[j].track_id, float(costs[i, j]))
            for i, j in matched]
