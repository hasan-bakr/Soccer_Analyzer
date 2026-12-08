"""Ground-only player fusion from camera detections and overlap evidence."""

import numpy as np

from .association import _project, _point
from .filter import _covariance

BOTTOM_STRIP_FRACTION = 0.20
BOTTOM_OCCLUSION_MIN_COVERAGE = 0.05
CROSS_REPROJ_BELOW_PX = 10.0
CROSS_REPROJ_PAD_PX = 10.0
RELATIVE_HEIGHT_DROP = 0.15
MODERATE_STEREO_D2 = 60.0


def _distance(delta, covariance):
    return float(delta @ np.linalg.solve(covariance, delta))


def _strip_coverage(strip, box):
    left, top, right, bottom = strip
    width = max(0.0, min(right, box[2]) - max(left, box[0]))
    height = max(0.0, min(bottom, box[3]) - max(top, box[1]))
    area = (right - left) * (bottom - top)
    return 0.0 if area <= 1e-9 else (width * height) / area


def _point_in_box(point, box, pad=0.0):
    return (box[0] - pad <= point[0] <= box[2] + pad
            and box[1] - pad <= point[1] <= box[3] + pad)


def _foreground_bottom_occluded(view):
    if not view.foreground_occluders:
        return False
    left, top, right, bottom = view.bbox_xyxy_px
    height = bottom - top
    if height <= 1e-6 or right <= left:
        return False
    strip = (left, bottom - BOTTOM_STRIP_FRACTION * height, right, bottom)
    return any(_strip_coverage(strip, occ) >= BOTTOM_OCCLUSION_MIN_COVERAGE
               for occ in view.foreground_occluders)


def _height_ratio(geometry, view, xy, config):
    foot_px = geometry.reproject_point(view.camera_id, (xy[0], xy[1], 0.0))
    head_px = geometry.reproject_point(
        view.camera_id, (xy[0], xy[1], config.height_prior_m * geometry.z_height_sign)
    )
    if not np.isfinite([*foot_px, *head_px]).all():
        return 1.0
    expected = abs(foot_px[1] - head_px[1])
    observed = view.bbox_xyxy_px[3] - view.bbox_xyxy_px[1]
    return float(observed / max(expected, 1.0))


def _cross_reproj_truncated(geometry, self_view, other_xy):
    if not self_view.foreground_occluders:
        return False
    reproj = geometry.reproject_point(self_view.camera_id, (other_xy[0], other_xy[1], 0.0))
    if not np.isfinite(reproj).all():
        return False
    if reproj[1] - self_view.bbox_xyxy_px[3] <= CROSS_REPROJ_BELOW_PX:
        return False
    return any(_point_in_box(reproj, occ, pad=CROSS_REPROJ_PAD_PX)
               for occ in self_view.foreground_occluders)


def update(ukf, geometry, views, config, *, audit=None, _cache=None):
    """Compare both cameras against the same uncorrected filter history."""
    candidates = {}
    for view in views:
        if view.timestamp_s < ukf.timestamp_s:
            continue
        forecast = ukf.copy()
        forecast.predict(view.timestamp_s)
        state, prior = forecast.estimate
        try:
            xy, cov = _project(geometry, view, False, config, _cache=_cache)
            box_h = max(0.0, view.bbox_xyxy_px[3] - view.bbox_xyxy_px[1])
            sigma_scale = (
                max(config.pixel_sigma, 0.05 * box_h) / config.pixel_sigma
                if config.pixel_sigma > 0 else 1.0
            )
            cov_eff = cov * (sigma_scale * sigma_scale)
            delta = xy - state[:2]
            d2 = _distance(delta, cov_eff + prior[:2, :2])
        except (ValueError, np.linalg.LinAlgError):
            continue
        predicted_px = geometry.reproject_point(view.camera_id, (*state[:2], 0.0))
        measured_px = _point(view, False)
        if not np.isfinite([*predicted_px, d2]).all():
            continue
        fg_bot_occ = _foreground_bottom_occluded(view)
        h_ratio = _height_ratio(geometry, view, xy, config) if audit is not None else None
        candidates[view.camera_id] = dict(
            view=view, xy=xy, cov=cov, cov_eff=cov_eff, delta=delta, d2=d2,
            error_m=float(np.linalg.norm(delta)),
            predicted_px=predicted_px, measured_px=measured_px,
            predicted_xy=state[:2], fg_bot_occ=fg_bot_occ, h_ratio=h_ratio,
            truncated=False,
        )

    items = sorted(
        candidates.values(),
        key=lambda item: (item["view"].timestamp_s, float(np.trace(item["cov_eff"]))),
    )
    dual = len(items) == 2 and abs(
        items[0]["view"].timestamp_s - items[1]["view"].timestamp_s) <= config.sync_tolerance_s
    overlap = any(item["view"].overlaps for item in items)
    agreement = None
    if dual:
        a, b = items
        agreement = _distance(a["xy"] - b["xy"], a["cov"] + b["cov"])
    consistent = dual and agreement <= config.max_cost

    if dual and not consistent:
        for idx, item in enumerate(items):
            other = items[1 - idx]
            # Do not mark a smooth, prior-consistent camera as truncated when the
            # other camera jumped far away (e.g. single-camera local ID swap).
            other_jumped = (other["error_m"] > max(0.90, item["error_m"] + 0.50))
            if other_jumped:
                item["truncated"] = False
                continue
            cross_trunc = _cross_reproj_truncated(geometry, item["view"], other["xy"])
            if item["fg_bot_occ"]:
                if item["h_ratio"] is None:
                    item["h_ratio"] = _height_ratio(geometry, item["view"], item["xy"], config)
                if other["h_ratio"] is None:
                    other["h_ratio"] = _height_ratio(geometry, other["view"], other["xy"], config)
                height_trunc = (other["h_ratio"] - item["h_ratio"]) >= RELATIVE_HEIGHT_DROP
            else:
                height_trunc = False
            item["truncated"] = bool(cross_trunc or height_trunc)

    truncated_count = sum(item["truncated"] for item in items) if dual else 0
    # For severe discrepancies (likely ID mismatch), prefer lower metric error
    # rather than lower Mahalanobis d2 (which biases toward the farther camera).
    preferred_by_meter = min(items, key=lambda item: item["error_m"])["view"].camera_id if items else None

    accepted = False
    for item in items:
        view = item["view"]
        d2 = item["d2"]
        delta = item["delta"]
        fg_bot_occ = item["fg_bot_occ"]
        inflate_prior = False

        if dual and consistent:
            if not fg_bot_occ:
                weight = max(.75, 1 / (1 + d2 / 6))
                inflate_prior = d2 > 12 and item["error_m"] > 0.75
                reason = "dual_consistent_clean"
            else:
                weight = 1 / (1 + d2 / 9)
                reason = "dual_consistent_overlap"
        elif dual and truncated_count == 1:
            if item["truncated"]:
                weight = 0.0
                reason = "dual_truncated_rejected"
            elif not fg_bot_occ:
                weight = max(.75, 1 / (1 + d2 / 9))
                inflate_prior = d2 > 12 and item["error_m"] > 0.75
                reason = "dual_clean_over_truncated"
            else:
                weight = 1 / (1 + d2 / 4)
                reason = "dual_occluded_over_truncated"
        elif dual and truncated_count == 2:
            weight = 1 / (1 + d2 / 4)
            reason = "dual_both_truncated"
        elif dual and agreement <= MODERATE_STEREO_D2:
            if not fg_bot_occ:
                weight = max(.65, 1 / (1 + d2 / 9))
                reason = "dual_moderate_clean"
            else:
                weight = 1 / (1 + d2 / 4)
                reason = "dual_moderate_occluded"
        elif dual:
            # Severe discrepancy (stereo_d2 > MODERATE_STEREO_D2): likely ID mismatch.
            if view.camera_id != preferred_by_meter:
                weight = 0.0
                reason = "dual_severe_rejected"
            elif fg_bot_occ or view.overlaps:
                weight = 1 / (1 + d2 / 4)
                reason = "dual_severe_preferred_overlap"
            else:
                weight = 1 / (1 + d2 / 9)
                reason = "dual_severe_preferred_clean"
        else:
            if fg_bot_occ or (not view.foreground_occluders and view.overlaps):
                weight = 1 / (1 + d2 / 4)
                reason = "single_overlap"
            else:
                weight = 1 / (1 + d2 / 9)
                reason = "single_clean"

        if audit is not None:
            audit.append(dict(camera=view.camera_id, local_id=view.track_id, time=view.timestamp_s,
                              dual=dual, overlap=overlap, fg_bot_occ=fg_bot_occ,
                              h_ratio=round(item["h_ratio"], 3), truncated=item["truncated"],
                              reason=reason, stereo_d2=agreement,
                              measured_xy_m=item["xy"].tolist(),
                              predicted_xy_m=item["predicted_xy"].tolist(),
                              delta_m=delta.tolist(), error_m=item["error_m"],
                              d2=d2, weight=weight,
                              measured_px=item["measured_px"].tolist(),
                              predicted_px=list(item["predicted_px"]),
                              pixel_error=float(np.linalg.norm(item["measured_px"] - item["predicted_px"]))))
        if weight < .5:
            continue
        ukf.predict(view.timestamp_s)
        if inflate_prior:
            for i in range(len(ukf.states)):
                ukf.covariances[i, :2, :2] += np.outer(delta, delta)
                ukf.covariances[i] = _covariance(ukf.covariances[i])
        accepted |= ukf.update(geometry, view, foot_weight=weight)
    return accepted
