"""Offline fusion of paired, timestamped player observations."""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .association import associate, _project, _triangulated_height
from .confirmation import FusionFrame, confirmed_track_starts
from .filter import PlayerFilter, _covariance
from .identity import StereoIdentities


@dataclass
class Step:
    frame_index: int
    timestamp_s: float
    accepted: bool
    state: np.ndarray
    covariance: np.ndarray
    predicted_state: np.ndarray | None
    predicted_covariance: np.ndarray | None
    cross_covariance: np.ndarray | None
    missing_camera: dict | None = None


def _smooth(history):
    """Run RTS on the moment-matched IMM states."""
    for current, successor in zip(reversed(history[:-1]), reversed(history[1:])):
        if successor.predicted_covariance is None:
            continue
        gain = np.linalg.solve(successor.predicted_covariance, successor.cross_covariance.T).T
        current.state += gain @ (successor.state - successor.predicted_state)
        current.covariance = _covariance(current.covariance + gain @ (
            successor.covariance - successor.predicted_covariance) @ gain.T)


def _missing_camera_geometry(ukf, geometry, tick, views, camera_ids, config):
    """Provide the missing ray from the prior without feeding it back as evidence."""
    if len(views) != 1 or len(camera_ids) != 2:
        return None
    observed = views[0]
    if not observed.measurement.has_valid_bot:
        return None
    missing = next((cam for cam in camera_ids if cam != observed.camera_id), None)
    if missing is None:
        return None
    timestamp = next((view.timestamp_s for group in tick for view in group
                      if view.camera_id == missing), observed.timestamp_s)
    if timestamp < ukf.timestamp_s or abs(timestamp - observed.timestamp_s) > config.sync_tolerance_s:
        return None
    forecast = deepcopy(ukf)
    forecast.predict(timestamp)
    x, y = forecast.estimate[0][:2]
    u, v = geometry.reproject_point(missing, (x, y, 0))
    if not np.isfinite([u, v]).all():
        return None
    predicted = SimpleNamespace(camera_id=missing, bbox_xyxy_px=(u, v, u, v))
    try:
        height = _triangulated_height(geometry, observed, predicted, False)
    except ValueError:
        height = None
    return dict(camera=missing, timestamp_s=timestamp, predicted_px=[u, v],
                observed_camera=observed.camera_id, triangulated_height_m=height)


def fuse(geometry, ticks, association_config, *, max_gap_s=0.4,
         association_ticks=None, continuous_update=None, required_lock_frames=5,
         enable_reattach=True):
    """Return confirmed segments keyed by global ID and segment start frame.

    Each tick is a pair of camera view lists. Results use native timestamps.
    Stereo pairing is resolved before the forward pass, so the first supporting
    observations of a subsequently confirmed pair can also be processed.
    """
    identities = StereoIdentities(required_frames=required_lock_frames)
    for index, (left, right) in enumerate(ticks if association_ticks is None else association_ticks):
        # Confirmed local IDs keep their mapping. Only unbound tracks compete
        # in Hungarian assignment, even when their boxes cross locked tracks.
        unbound_left = [view for view in left if identities.global_id(0, view.track_id) is None]
        unbound_right = [view for view in right if identities.global_id(1, view.track_id) is None]
        identities.update(index, associate(geometry, unbound_left, unbound_right, association_config))
        if enable_reattach:
            active_left_gids = {
                gid for view in left if (gid := identities.global_id(0, view.track_id)) is not None
            }
            active_right_gids = {
                gid for view in right if (gid := identities.global_id(1, view.track_id)) is not None
            }
            unbound_left = [view for view in left if identities.global_id(0, view.track_id) is None]
            waiting_right = [
                view for view in right
                if (gid := identities.global_id(1, view.track_id)) is not None
                and gid not in active_left_gids
            ]
            if unbound_left and waiting_right:
                re_left = associate(geometry, unbound_left, waiting_right, association_config)
                identities.update_reattach(
                    index, 0, [(l_id, identities.global_id(1, r_id)) for l_id, r_id, _ in re_left]
                )
            else:
                identities.update_reattach(index, 0, ())

            unbound_right = [view for view in right if identities.global_id(1, view.track_id) is None]
            waiting_left = [
                view for view in left
                if (gid := identities.global_id(0, view.track_id)) is not None
                and gid not in active_right_gids
            ]
            if waiting_left and unbound_right:
                re_right = associate(geometry, waiting_left, unbound_right, association_config)
                identities.update_reattach(
                    index, 1, [(r_id, identities.global_id(0, l_id)) for l_id, r_id, _ in re_right]
                )
            else:
                identities.update_reattach(index, 1, ())

    camera_ids = set(geometry.models) if continuous_update is not None else set()
    active = {}
    segments = {}
    for index, tick in enumerate(ticks):
        timestamps = [view.timestamp_s for views in tick for view in views]
        if not timestamps:
            continue
        end_time = max(timestamps)
        grouped = {}
        for camera_index, views in enumerate(tick):
            for view in views:
                global_id = identities.global_id(camera_index, view.track_id)
                if global_id is not None:
                    grouped.setdefault(global_id, []).append(view)
        for global_id in active.keys() | grouped.keys():
            ukf, last_seen, history = active.get(global_id, (None, None, None))
            if ukf is not None and end_time - last_seen > max_gap_s:
                del active[global_id]
                ukf = None
            views = sorted(grouped.get(global_id, []), key=lambda view: view.timestamp_s)
            forecast = (None, None, None)
            accepted = False
            if ukf is None:
                for i, view in enumerate(views):
                    measurement = view.measurement
                    if not (measurement.has_valid_bot or measurement.has_valid_top):
                        continue
                    try:
                        xy, xy_cov = _project(
                            geometry, view, not measurement.has_valid_bot, association_config)
                    except ValueError:
                        continue
                    cov = np.diag([1., 1., 9., 9., association_config.height_sigma_m**2])
                    cov[:2, :2] = xy_cov
                    ukf = PlayerFilter(view.timestamp_s, [*xy, 0, 0, association_config.height_prior_m], cov)
                    views = views[i + 1:]
                    last_seen = view.timestamp_s
                    history = segments.setdefault((global_id, index), [])
                    break
                if ukf is None:
                    continue
            else:
                dt = end_time - ukf.timestamp_s
                transition = np.eye(5)
                transition[:2, 2:4] = np.eye(2) * dt
                _, cov = ukf.estimate
                # Predict an independent copy to retain the prior at this tick.
                predicted = deepcopy(ukf)
                predicted.predict(end_time)
                forecast = (*predicted.estimate, cov @ transition.T)
            missing_camera = _missing_camera_geometry(
                ukf, geometry, tick, views, camera_ids, association_config
            )
            if continuous_update is not None:
                accepted = continuous_update(ukf, geometry, views, association_config)
                if accepted:
                    last_seen = ukf.timestamp_s
            else:
                for view in views:
                    if view.timestamp_s >= ukf.timestamp_s and ukf.update(geometry, view):
                        accepted = True
                        last_seen = view.timestamp_s
            ukf.predict(end_time)
            history.append(Step(index, end_time, accepted, *ukf.estimate, *forecast, missing_camera))
            active[global_id] = ukf, last_seen, history

    confirmed = {}
    for (global_id, _), history in segments.items():
        starts = confirmed_track_starts({
            global_id: [FusionFrame(step.frame_index, step.accepted) for step in history]
        })
        if global_id not in starts:
            continue
        end = max(i for i, step in enumerate(history) if step.accepted)
        history = history[:end + 1]
        _smooth(history)
        start = starts[global_id]
        confirmed[global_id, start] = [step for step in history if step.frame_index >= start]
    return confirmed
