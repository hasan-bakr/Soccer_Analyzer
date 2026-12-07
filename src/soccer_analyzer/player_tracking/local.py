"""Camera-local player tracks in the original image coordinate system."""

from dataclasses import dataclass, field
from itertools import combinations
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class _Track:
    box: np.ndarray
    velocity: np.ndarray
    last_seen: float
    confidence: float
    motion: np.ndarray
    covariance: np.ndarray
    missed_times: list[float] = field(default_factory=list)
    velocity_initialized: bool = False


def _center(box):
    return (box[:2] + box[2:]) / 2


def _motion_update(motion, covariance, dt, center):
    transition = np.array([[1., dt], [0., 1.]])
    acceleration = np.array([dt**2 / 2, dt])
    predicted = transition @ motion
    prior = transition @ covariance @ transition.T + 90000 * np.outer(acceleration, acceleration)
    variance = 9.0
    gain = prior[:, 0] / (prior[0, 0] + variance)
    corrected = predicted + gain[:, None] * (center - predicted[0])
    residual = np.eye(2) - np.outer(gain, [1., 0.])
    posterior = residual @ prior @ residual.T + variance * np.outer(gain, gain)
    return corrected, posterior


def _observe(track, box, timestamp, score):
    """Replay ORU from the last real posterior through the observed return."""
    start = _center(track.box)
    end = _center(box).copy()
    prior_h = track.box[3] - track.box[1]
    new_h = box[3] - box[1]
    # Guard vertical velocity against sudden bottom-edge truncation while top stays steady.
    if prior_h > 1.0:
        bottom_jump_up = track.box[3] - box[3]
        top_delta = box[1] - track.box[1]
        if bottom_jump_up > 0.18 * prior_h and (prior_h - new_h) > 0.18 * prior_h and abs(top_delta) < 0.10 * prior_h:
            end[1] = start[1] + top_delta
    duration = timestamp - track.last_seen
    motion, covariance = track.motion.copy(), track.covariance
    if not track.velocity_initialized:
        motion[1] = (end - start) / duration
    previous = track.last_seen
    for time in (*track.missed_times, timestamp):
        fraction = (time - track.last_seen) / duration
        center = start + fraction * (end - start)
        motion, covariance = _motion_update(motion, covariance, time - previous, center)
        previous = time
    return _Track(box, motion[1], timestamp, score, motion, covariance,
                  velocity_initialized=True)


def _direction_factor(track, candidate, *, min_speed_px_s=40.0, min_disp_px=5.0, weight=0.15):
    """OC-SORT momentum factor in [1 - weight, 1 + weight] favoring consistent direction."""
    if not track.velocity_initialized or weight <= 0:
        return 1.0
    speed = float(np.linalg.norm(track.velocity))
    if speed < min_speed_px_s:
        return 1.0
    disp = _center(candidate) - _center(track.box)
    dist = float(np.linalg.norm(disp))
    if dist < min_disp_px:
        return 1.0
    cos_sim = float(np.dot(track.velocity, disp) / (speed * dist))
    return (1.0 - weight) + weight * cos_sim


def _buffered_iou(first, second, padding):
    def expand(box):
        margin = (box[2:] - box[:2]) * padding
        return box[:2] - margin, box[2:] + margin

    a0, a1 = expand(first)
    b0, b1 = expand(second)
    intersection = np.maximum(0, np.minimum(a1, b1) - np.maximum(a0, b0)).prod()
    return intersection / ((a1 - a0).prod() + (b1 - b0).prod() - intersection)


def _upper_half(box):
    upper = box.copy()
    upper[3] = (box[1] + box[3]) / 2
    return upper


def _foot(box):
    return ((box[0] + box[2]) / 2, box[3])


def _covered(foot, foreground, target_bottom):
    x, y = foot
    return any(box[0] <= x <= box[2] and box[1] <= y <= box[3]
               and box[3] > target_bottom for box in foreground)


def _fraction_inside(box, other):
    span = np.maximum(0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2]))
    return span.prod() / (box[2:] - box[:2]).prod()


class LocalPlayerTracker:
    """Associate detections and emit short positional predictions during gaps.

    Create one instance per camera. Times are in seconds and boxes use native
    image pixels. Confidence on a prediction is the last detection confidence.
    """

    def __init__(self, camera_id, image_shape, *, high_score=0.55,
                 low_score=0.22, max_gap_s=0.4, min_iou=0.3,
                 ground_project=None, ground_speed_m_s=9.0, ambiguity_margin=0.04,
                 direction_weight=0.15, coast_on_ambiguity=False):
        self.camera_id = camera_id
        self.height, self.width = image_shape
        if not (self.height > 0 and self.width > 0
                and 0 <= low_score <= high_score <= 1
                and isfinite(ground_speed_m_s) and ground_speed_m_s > 0
                and 0 <= ambiguity_margin < 1
                and 0 <= direction_weight < 0.5
                and isfinite(max_gap_s) and max_gap_s > 0 and 0 < min_iou <= 1):
            raise ValueError("Invalid image shape or tracker settings")
        self.high_score = high_score
        self.low_score = low_score
        self.max_gap_s = max_gap_s
        self.min_iou = min_iou
        self.ground_project = ground_project
        self.ground_speed_m_s = ground_speed_m_s
        self.ambiguity_margin = ambiguity_margin
        self.direction_weight = direction_weight
        self.coast_on_ambiguity = coast_on_ambiguity
        self._last_timestamp = None
        self._next_id = 1
        self._tracks = {}

    def _clip(self, box):
        return np.clip(box, 0, [self.width, self.height] * 2)

    def _similarity(self, track, predicted, candidate, foreground, elapsed, padding):
        prior = track.box
        foot = _foot(predicted)
        height = predicted[3] - predicted[1]
        clipped_bottom = candidate[3] >= self.height
        shortened = predicted[3] - candidate[3] > 0.12 * height
        occluded = shortened and _covered(foot, foreground, predicted[3])
        direction = _direction_factor(track, candidate, weight=self.direction_weight)
        if occluded:
            return _buffered_iou(_upper_half(predicted), _upper_half(candidate), padding) * direction
        overlap = _buffered_iou(predicted, candidate, padding) * direction
        if self.ground_project is None or clipped_bottom:
            return overlap
        if prior[3] >= self.height or _covered(_foot(candidate), foreground, candidate[3]):
            return overlap
        try:
            before = np.asarray(self.ground_project(_foot(prior)), dtype=float)
            after = np.asarray(self.ground_project(_foot(candidate)), dtype=float)
        except ValueError:
            return overlap
        distance = np.linalg.norm(after - before)
        if not isfinite(distance):
            return overlap
        width = candidate[2] - candidate[0]
        width_ratio = width / (prior[2] - prior[0])
        uncertainty = max(1.0, width_ratio)
        scale = (0.25 + self.ground_speed_m_s * elapsed) * uncertainty
        return overlap * np.exp(-0.5 * (distance / scale)**2)

    def _resolve_two_tracks(self, predictions, candidates, timestamp):
        """Resolve a local two-to-three collision before confidence passes."""
        claimed = set()
        suppressed = set()
        observed = set()
        possible = []
        for a, b in combinations(predictions, 2):
            first, second = predictions[a], predictions[b]
            overlap = max(_fraction_inside(first, second), _fraction_inside(second, first))
            if overlap < .18:
                continue
            neighbors = {
                i for i, (box, _) in enumerate(candidates)
                if max(_fraction_inside(box, first), _fraction_inside(box, second)) >= .45
            }
            if len(neighbors) == 3:
                possible.append(((a, b), neighbors))
        for keys, neighbors in possible:
            # Leave multi-player clusters to the ordinary ambiguity policy.
            if any(keys != other_keys and (set(keys) & set(other_keys) or neighbors & other)
                   for other_keys, other in possible):
                continue
            choices = sorted(neighbors)
            scores = np.array([
                [
                    _buffered_iou(predictions[key], candidates[i][0], .25)
                    * _direction_factor(self._tracks[key], candidates[i][0], weight=self.direction_weight)
                    for i in choices
                ]
                for key in keys
            ])
            cost = np.where(scores >= self.min_iou, 1 - scores, 10.)
            rows, cols = linear_sum_assignment(cost)
            if any(scores[row, col] < self.min_iou for row, col in zip(rows, cols)):
                continue
            for row, col in zip(rows, cols):
                key, i = keys[row], choices[col]
                box, confidence = candidates[i]
                self._tracks[key] = _observe(self._tracks[key], box, timestamp, confidence)
                claimed.add(i)
                observed.add(key)
            suppressed.update(neighbors - claimed)
        return observed, claimed | suppressed

    def update(self, detections, timestamp_s):
        """Advance exactly one frame, including frames with no detections."""
        if not isfinite(timestamp_s) or (
            self._last_timestamp is not None and timestamp_s <= self._last_timestamp
        ):
            raise ValueError("Camera timestamps must be finite and strictly increasing")

        high, low, weak = [], [], []
        for detection in detections:
            box = np.asarray(detection["box"], dtype=float)
            score = float(detection["score"])
            if box.shape != (4,) or not np.isfinite(box).all() or not 0 <= score <= 1:
                raise ValueError("Expected a finite xyxy box and confidence in [0, 1]")
            box = self._clip(box)
            if np.any(box[2:] <= box[:2]) or score < min(self.low_score, .10):
                continue
            candidates = high if score >= self.high_score else low if score >= self.low_score else weak
            candidates.append((box, score))

        scene = [box for box, _ in (*high, *low)]
        self._last_timestamp = timestamp_s
        self._tracks = {
            key: track for key, track in self._tracks.items()
            if timestamp_s - track.last_seen <= self.max_gap_s
        }
        predictions = {}
        for key, track in self._tracks.items():
            elapsed = timestamp_s - track.last_seen
            shift = track.velocity * elapsed
            predictions[key] = track.box + np.tile(shift, 2)

        occlusion_tracks = {
            key for key, box in predictions.items()
            if any(other != key and max(_fraction_inside(box, other_box),
                                         _fraction_inside(other_box, box)) >= .18
                   for other, other_box in predictions.items())
        }
        combined = high + low
        observed, consumed = self._resolve_two_tracks(predictions, combined, timestamp_s)
        n_high = len(high)
        high = [entry for i, entry in enumerate(high) if i not in consumed]
        low = [entry for i, entry in enumerate(low, n_high) if i not in consumed]
        unmatched = set(predictions) - observed
        remaining_high = []
        for candidates, padding in ((high, 0.34), (low, 0.25)):
            keys = sorted(unmatched)
            used = set()
            if keys and candidates:
                similarity = np.array([
                    [self._similarity(
                        self._tracks[key], predictions[key], box,
                        [other for other in scene if other is not box],
                        timestamp_s - self._tracks[key].last_seen, padding,
                    ) for box, _ in candidates]
                    for key in keys
                ])
                eligible = similarity >= self.min_iou
                column_close = eligible & (
                    similarity >= similarity.max(axis=0) - self.ambiguity_margin
                )
                row_close = eligible & (
                    similarity >= similarity.max(axis=1, keepdims=True) - self.ambiguity_margin
                )
                contested = column_close & (column_close.sum(axis=0) > 1)
                uncertain = contested.any(axis=1) | (row_close.sum(axis=1) > 1)
                if self.coast_on_ambiguity:
                    used.update(int(col) for col in np.flatnonzero(contested.any(axis=0)))
                else:
                    for row in np.flatnonzero(uncertain):
                        key = keys[row]
                        del self._tracks[key]
                        unmatched.remove(key)
                similarity[uncertain] = -1

                # Invalid pairs must never displace a feasible match.
                cost = np.where(similarity >= self.min_iou, 1 - similarity,
                                len(keys) + len(candidates))
                rows, columns = linear_sum_assignment(cost)
                for row, column in zip(rows, columns):
                    if similarity[row, column] < self.min_iou:
                        continue
                    key = keys[row]
                    box, score = candidates[column]
                    track = self._tracks[key]
                    self._tracks[key] = _observe(track, box, timestamp_s, score)
                    unmatched.remove(key)
                    observed.add(key)
                    used.add(column)
            remaining = [item for index, item in enumerate(candidates) if index not in used]
            if candidates is high:
                remaining_high = remaining
            else:
                weak.extend(remaining)

        recovered = set()
        for key in sorted(unmatched & occlusion_tracks):
            prior = self._tracks[key].box
            prediction = predictions[key]
            options = []
            for index, (box, score) in enumerate((*remaining_high, *weak)):
                if index in recovered:
                    continue
                if any(_fraction_inside(box, self._tracks[other].box) > .65 for other in observed):
                    continue
                similarity = _buffered_iou(_upper_half(prediction), _upper_half(box), .25)
                if similarity >= .50 and _fraction_inside(box, prior) >= .25:
                    options.append((similarity, index, box, score))
            options.sort(key=lambda item: item[0], reverse=True)
            if not options or (len(options) > 1 and options[0][0] - options[1][0] <= self.ambiguity_margin):
                continue
            _, index, box, score = options[0]
            self._tracks[key] = _observe(self._tracks[key], box, timestamp_s, score)
            unmatched.remove(key)
            observed.add(key)
            recovered.add(index)

        live_overlap = occlusion_tracks & self._tracks.keys()
        for index, (box, score) in enumerate(remaining_high):
            if index in recovered:
                continue
            covered = [key for key in live_overlap
                       if _fraction_inside(box, self._tracks[key].box) >= .18]
            if len(covered) >= 2 or any(
                _fraction_inside(box, self._tracks[key].box) >= .80 for key in covered
            ):
                continue
            # Never spawn a duplicate local ID on top of an alive coasting track's prediction.
            if self.coast_on_ambiguity and any(
                _buffered_iou(box, predictions[key], 0.0) >= 0.45
                or _fraction_inside(box, predictions[key]) >= 0.65
                for key in unmatched if key in predictions
            ):
                continue
            key = self._next_id
            self._next_id += 1
            self._tracks[key] = _Track(
                box, np.zeros(2), timestamp_s, score,
                np.stack((_center(box), np.zeros(2))), np.diag([9., 2500.]),
            )
            observed.add(key)

        for key in unmatched:
            self._tracks[key].missed_times.append(timestamp_s)

        output = []
        for key, track in self._tracks.items():
            seen = key in observed
            box = track.box if seen else self._clip(predictions[key])
            if np.all(box[2:] > box[:2]):
                output.append({
                    "camera_id": self.camera_id,
                    "track_id": key,
                    "timestamp_s": timestamp_s,
                    "image_shape": (self.height, self.width),
                    "bbox_xyxy_px": tuple(box.tolist()),
                    "confidence": track.confidence,
                    "observed": seen,
                })
        return output
