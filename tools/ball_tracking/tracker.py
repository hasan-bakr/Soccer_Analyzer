"""Single-ball tracking with short player interaction context, in a 1920-long-edge space."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Settings:
    high: float = 0.4
    low: float = 0.1
    free_gap: float = 0.2
    interaction_gap: float = 0.0
    max_speed: float = 600.0
    jump_margin: float = 20.0
    weak_timeout: float = 0.6
    player_gap: float = 0.12
    confirm_hits: int = 2
    max_gate: float = 100.0
    acceleration_std: float = 6.0

    def validate(self):
        if not all(math.isfinite(v) for v in (self.high, self.low, self.free_gap, self.interaction_gap, self.weak_timeout, self.player_gap, self.max_gate, self.acceleration_std, self.max_speed, self.jump_margin)):
            raise ValueError("Tracker settings must be finite")
        if not 0 < self.low <= self.high <= 1:
            raise ValueError("Require 0 < low <= high <= 1")
        if min(self.free_gap, self.weak_timeout, self.player_gap) <= 0:
            raise ValueError("Timeouts must be positive")
        if self.interaction_gap < 0 or self.max_speed <= 0 or self.jump_margin < 0:
            raise ValueError("Invalid interaction or motion limits")
        if self.confirm_hits < 2 or self.max_gate <= 0 or self.acceleration_std <= 0:
            raise ValueError("Invalid tracker configuration")
        return self


def center(box):
    box = np.asarray(box, dtype=float)
    return (box[:2] + box[2:]) / 2


def contains(box, point, margin=0):
    return box[0]-margin <= point[0] <= box[2]+margin and box[1]-margin <= point[1] <= box[3]+margin


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return inter / max(1e-9, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def valid_detection(p):
    b = np.asarray(p["box"], float)
    return b.shape == (4,) and np.isfinite(b).all() and b[2] > b[0] and b[3] > b[1] and math.isfinite(p["score"])


class PlayerLinker:
    """Short-lived box association only; IDs are not jersey numbers or permanent identities."""
    def __init__(self, max_age=0.12):
        self.max_age = max_age
        self.serial = 0
        self.tracks = {}

    def reset(self):
        self.tracks.clear()

    def step(self, detections, seconds):
        dt = seconds * 25
        detections = [d for d in (detections or []) if valid_detection(d)]
        ids = list(self.tracks)
        cost = np.full((len(ids), len(detections)), 1e6)
        for i, key in enumerate(ids):
            track = self.tracks[key]
            predicted = track["box"] + np.tile(track["velocity"]*dt, 2)
            for j, d in enumerate(detections):
                height = max(10., predicted[3]-predicted[1])
                dist = np.linalg.norm(center(d["box"])-center(predicted)) / height
                overlap = iou(predicted, d["box"])
                ratio = (d["box"][3]-d["box"][1]) / height
                if 0.5 < ratio < 2 and (overlap > .05 or dist < .65):
                    cost[i, j] = 1-overlap + .4*dist
        matches, used = {}, set()
        if len(ids) and detections:
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                if cost[i, j] < 1e5:
                    matches[ids[i]] = j
                    used.add(j)
        result = []
        for key in ids:
            t = self.tracks[key]
            previous = t["box"].copy()
            if key in matches:
                d = detections[matches[key]]
                t["box"] = np.asarray(d["box"], float)
                elapsed = t["age"] + seconds
                measured_velocity = (center(t["box"])-t["observed_center"]) / max(elapsed*25, 1e-6)
                t["velocity"] = .7*measured_velocity + .3*t["velocity"]
                t["observed_center"] = center(t["box"])
                t["age"], t["score"] = 0., d["score"]
            else:
                t["age"] += seconds
                t["velocity"] *= 0.5**dt
                t["box"] += np.tile(t["velocity"]*dt, 2)
            if t["age"] > self.max_age + 1e-6:
                del self.tracks[key]
                continue
            result.append(dict(id=key, box=t["box"].tolist(), previous_box=previous.tolist(),
                               delta=(center(t["box"])-center(previous)).tolist(),
                               observed=key in matches, age=t["age"], score=t["score"]))
        for j, d in enumerate(detections):
            if j in used:
                continue
            self.serial += 1
            box = np.asarray(d["box"], float)
            self.tracks[self.serial] = dict(box=box, velocity=np.zeros(2), observed_center=center(box),
                                           age=0., score=d["score"])
            result.append(dict(id=self.serial, box=box.tolist(), previous_box=box.tolist(),
                               delta=[0., 0.], observed=True, age=0., score=d["score"]))
        return result


class BallTracker:
    def __init__(self, frame_size, settings=None):
        self.width, self.height = frame_size
        self.cfg = (settings or Settings()).validate()
        self.serial = 0
        self.reset()

    def reset(self, clear_memory=True):
        if clear_memory:
            self.motion_anchor = None
            self.motion_age = 0.
            self.motion_velocity = np.zeros(2)
        self.x = self.P = self.wh = None
        self.hits = 0
        self.missing = self.since_high = 0.
        self.owner = self.offset = None
        self.pending_strong = []

    def birth(self, p):
        box = np.asarray(p["box"], float)
        self.serial += 1
        self.x = np.r_[center(box), [0., 0.]]
        self.P = np.diag([16., 16., 400., 400.])
        self.wh = box[2:]-box[:2]
        self.hits = 1
        self.missing = self.since_high = 0.
        self.owner = self.offset = None

    def reachable(self, p):
        if self.motion_anchor is None:
            return True
        velocity = self.motion_velocity
        speed = float(np.linalg.norm(velocity))
        age = self.motion_age
        location = center(p["box"])
        # Expand displacement with measured speed; also test deviation from the
        # expected trajectory. Only strong measurements update this velocity.
        travel_limit = self.cfg.jump_margin + max(self.cfg.max_speed, 1.8*speed)*age
        expected = self.motion_anchor + velocity*age
        residual_limit = self.cfg.jump_margin + (self.cfg.max_speed + .75*speed)*age
        return (np.linalg.norm(location-self.motion_anchor) <= travel_limit and
                np.linalg.norm(location-expected) <= residual_limit)

    def empty(self, ps):
        high = [p for p in ps if p["score"] >= self.cfg.high and self.reachable(p)]
        if high:
            self.birth(max(high, key=lambda p: p["score"]))
        return self.result("tentative" if high else "lost", displayed=False)

    def result(self, status, displayed=True, player=None, measurement=None, rejected=0):
        region = status == "interaction_region"
        point = displayed and not region and self.x is not None
        out = dict(status=status, displayed=displayed, mode="interaction" if self.owner is not None else "free",
                   track_id=self.serial if self.x is not None else None,
                   context_player_id=self.owner,
                   # A body region is deliberately not exported as a precise ball coordinate.
                   point=None, ball_box=None, interaction_box=None, measurement_box=None,
                   score=None, missing_seconds=self.missing,
                   since_high_seconds=self.since_high, weak_prefilter_rejections=rejected)
        if point:
            out["point"] = self.x[:2].tolist()
            out["ball_box"] = np.r_[self.x[:2]-self.wh/2, self.x[:2]+self.wh/2].tolist()
        if player is not None:
            out["interaction_box"] = player["box"]
            out["player_observed"] = player["observed"]
        if measurement is not None:
            out["measurement_box"] = measurement["box"]
            out["score"] = measurement["score"]
        return out

    def strong_measurement(self, detection, velocity=None):
        """Commit actual ball evidence without substituting player motion."""
        location = center(detection["box"])
        if velocity is None:
            velocity = self.motion_velocity.copy()
            if self.motion_anchor is not None and self.motion_age > 0:
                measured = (location-self.motion_anchor)/self.motion_age
                velocity = .7*measured + .3*velocity
        if self.x is None:
            self.birth(detection)
        else:
            self.hits += 1
        self.x = np.r_[location, np.asarray(velocity)/25.]
        self.wh = np.asarray(detection["box"], float)[2:]-np.asarray(detection["box"], float)[:2]
        self.P = np.diag([16., 16., 400., 400.])
        self.motion_anchor = location
        self.motion_velocity = np.asarray(velocity).copy()
        self.motion_age = self.missing = self.since_high = 0.
        self.owner = self.offset = None
        self.pending_strong = []
        return self.result("measured_high" if self.hits >= self.cfg.confirm_hits else "tentative",
                           self.hits >= self.cfg.confirm_hits, measurement=detection)

    def strong_proposal(self, high, player, seconds):
        """Try normal continuity first; verify impulse motion as a separate hypothesis."""
        expected = None if self.motion_anchor is None else self.motion_anchor+self.motion_velocity*self.motion_age
        anchor = None
        radius = 0.
        if player is not None:
            box = np.asarray(player["box"], float)
            anchor = box[:2]+self.offset*(box[2:]-box[:2])
            radius = max(self.cfg.jump_margin, .25*(box[3]-box[1]))
        credible = []
        for p in high:
            location = center(p["box"])
            distance = 0. if expected is None else float(np.linalg.norm(location-expected))
            if anchor is not None and np.linalg.norm(location-anchor) > self.cfg.max_gate:
                continue  # Distant replacement of context requires the two-observation hypothesis.
            if self.reachable(p):
                credible.append((distance, p))
            elif anchor is not None and np.linalg.norm(location-anchor) <= radius:
                credible.append((float(np.linalg.norm(location-anchor)), p))
        if credible:
            return min(credible, key=lambda pair: pair[0]+10*(1-pair[1]["score"]))[1], None
        # Never prefilter these candidates with the old velocity: a kick/bounce
        # explicitly contradicts it. Require two strong observations whose own
        # motion can connect back to the last actual ball observation.
        alternatives = []
        for old in self.pending_strong:
            elapsed = seconds
            for p in high:
                q, location = center(old["box"]), center(p["box"])
                velocity = (location-q)/elapsed
                speed = float(np.linalg.norm(velocity))
                age = max(0., self.motion_age-seconds)
                if self.motion_anchor is None:
                    continue
                connection = np.linalg.norm(q-self.motion_anchor)
                limit = self.cfg.jump_margin+max(self.cfg.max_speed, 1.8*speed)*age
                backward_error = np.linalg.norm(q-velocity*age-self.motion_anchor)
                tolerance = self.cfg.jump_margin+(self.cfg.max_speed+.75*speed)*age
                if connection <= limit and backward_error <= tolerance:
                    alternatives.append((backward_error+10*(2-old["score"]-p["score"]), p, velocity))
        if alternatives:
            _, p, velocity = min(alternatives, key=lambda item: item[0])
            return p, velocity
        return None, None

    def step(self, ps, players, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Frame delta must be finite and positive")
        if seconds > 1.:
            self.reset()
        cfg = self.cfg
        ps = [p for p in ps if valid_detection(p) and p["score"] >= cfg.low]
        self.motion_age += seconds
        byid = {p["id"]: p for p in players}
        if self.owner not in byid:
            self.owner = self.offset = None
        player = byid.get(self.owner)
        high = [p for p in ps if p["score"] >= cfg.high]
        chosen, impulse_velocity = self.strong_proposal(high, player, seconds)
        if chosen is not None:
            return self.strong_measurement(chosen, impulse_velocity)
        self.pending_strong = high
        if self.x is None:
            return self.result("lost", False)

        dt = seconds*25
        previous = self.x.copy()
        predicted = previous[:2]+previous[2:]*dt
        short = float(min(self.wh))
        weak_radius = max(6., 2*short)
        weak = [p for p in ps if p["score"] < cfg.high
                and np.linalg.norm(center(p["box"])-predicted) <= weak_radius]
        ambiguous = False
        # Context is only a region hypothesis on a missing observation. It never
        # edits the measured ball state or its measured velocity.
        if player is None and not weak and self.missing <= .04+1e-6 and self.hits >= cfg.confirm_hits:
            options = [p for p in players if p["age"] <= .08+1e-6
                       and contains(p["previous_box"], previous[:2], max(3., short*.75))]
            scored = sorted([(float(np.linalg.norm(center(p["previous_box"])-previous[:2]) /
                                    max(10., p["box"][3]-p["box"][1])), p) for p in options],
                            key=lambda item: item[0])
            ambiguous = len(scored) > 1 and scored[1][0]-scored[0][0] < .12
            if scored and not ambiguous:
                player = scored[0][1]
                self.owner = player["id"]
                box = np.asarray(player["previous_box"], float)
                self.offset = np.clip((previous[:2]-box[:2])/np.maximum(box[2:]-box[:2], 1), 0, 1)

        self.missing += seconds
        self.since_high += seconds
        interaction_limit = cfg.interaction_gap if cfg.interaction_gap > 0 else float("inf")
        if player is not None:
            # A weak candidate on the body cannot turn an occlusion hypothesis
            # into a measured ball coordinate or refresh motion evidence.
            if self.since_high <= interaction_limit+1e-6:
                return self.result("interaction_region", self.hits >= cfg.confirm_hits,
                                   player=player, rejected=sum(p["score"] < cfg.high for p in ps))
            self.reset(clear_memory=False)
            return self.result("lost", False)

        F = np.array([[1., 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        G = np.array([[.5*dt*dt, 0], [0, .5*dt*dt], [dt, 0], [0, dt]])
        self.x = F@self.x
        self.P = F@self.P@F.T+G@G.T*cfg.acceleration_std**2
        H = np.array([[1., 0, 0, 0], [0, 1, 0, 0]])
        proposals = []
        for p in weak:
            innovation = center(p["box"])-self.x[:2]
            R = np.eye(2)*(2+4*(1-p["score"]))**2
            S = H@self.P@H.T+R
            d2 = float(innovation@np.linalg.solve(S, innovation))
            if d2 <= 5.99:
                proposals.append((d2+.5*(1-p["score"]), p, innovation, R, S))
        measurement = None
        if proposals:
            _, measurement, innovation, R, S = min(proposals, key=lambda item: item[0])
            K = np.linalg.solve(S, (self.P@H.T).T).T
            K[2:, :] = 0
            self.x += K@innovation
            I = np.eye(4)-K@H
            self.P = I@self.P@I.T+K@R@K.T
            self.missing = 0.
        if (self.hits < cfg.confirm_hits or self.missing > cfg.free_gap+1e-6
            or self.since_high > cfg.weak_timeout+1e-6
            or not (0 <= self.x[0] < self.width and 0 <= self.x[1] < self.height)):
            self.reset(clear_memory=False)
            return self.result("lost", False)
        status = "uncertain" if ambiguous else "measured_low" if measurement else "predicted"
        return self.result(status, not ambiguous, measurement=measurement,
                           rejected=sum(p["score"] < cfg.high for p in ps)-len(weak))


class SceneCut:
    """Conservative appearance discontinuity check; configurable and optional."""
    def __init__(self, correlation=.35):
        self.threshold = correlation
        self.previous = None

    def step(self, image):
        import cv2
        small = cv2.cvtColor(cv2.resize(image, (64, 36)), cv2.COLOR_BGR2GRAY)
        cut = False
        if self.previous is not None:
            difference = float(np.mean(np.abs(small.astype(float)-self.previous)))
            score = float(cv2.matchTemplate(small, self.previous, cv2.TM_CCOEFF_NORMED)[0, 0])
            cut = (difference > 18 and score < self.threshold) or (difference > 40 and (np.std(small) < 1 or np.std(self.previous) < 1))
        self.previous = small
        return cut
