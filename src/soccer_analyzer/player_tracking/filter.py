"""Two-mode player IMM-UKF in metric world coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    acceleration_sigma: tuple[float, float] = (2.0, 7.0)
    pixel_sigma: float = 5.0
    height_sigma_per_sqrt_s: float = 0.0001
    robust_gate: float = 9.0
    transition: tuple = ((0.92, 0.08), (0.15, 0.85))


def _covariance(matrix):
    matrix = (matrix + matrix.T) / 2
    eigenvalues, basis = np.linalg.eigh(matrix)
    return (basis * np.maximum(eigenvalues, 1e-10)) @ basis.T


def _mixture(states, covariance, weights):
    mean = weights @ states
    deltas = states - mean
    return mean, np.einsum("i,ijk->jk", weights, covariance) + (deltas.T * weights) @ deltas


class PlayerFilter:
    """Track [X, Y, Vx, Vy, H] for one candidate global identity.

    Initialize from independently obtained metric XY and height prior. The
    first call to update must use observations subsequent to initialization.
    """

    def __init__(self, timestamp_s, state, covariance, config=Config()):
        self.timestamp_s = timestamp_s
        self.config = config
        self.states = np.tile(np.asarray(state, dtype=float), (2, 1))
        self.covariances = np.tile(_covariance(np.asarray(covariance, dtype=float)), (2, 1, 1))
        self.probabilities = np.array([0.8, 0.2])

    def copy(self):
        clone = PlayerFilter.__new__(PlayerFilter)
        clone.timestamp_s = self.timestamp_s
        clone.config = self.config
        clone.states = self.states.copy()
        clone.covariances = self.covariances.copy()
        clone.probabilities = self.probabilities.copy()
        return clone

    @property
    def estimate(self):
        return _mixture(self.states, self.covariances, self.probabilities)

    def predict(self, timestamp_s):
        dt = timestamp_s - self.timestamp_s
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("Filter timestamps must be finite and nondecreasing")
        if dt == 0:
            return
        joint = self.probabilities[:, None] * np.asarray(self.config.transition)
        flow = np.eye(5)
        flow[:2, 2:4] = np.eye(2) * dt
        acceleration = np.vstack((np.eye(2) * dt**2 / 2, np.eye(2) * dt, np.zeros((1, 2))))
        next_states, next_covariances = [], []
        for mode, sigma in enumerate(self.config.acceleration_sigma):
            weights = joint[:, mode] / joint[:, mode].sum()
            mean, cov = _mixture(self.states, self.covariances, weights)
            noise = sigma**2 * acceleration @ acceleration.T
            noise[4, 4] = dt * self.config.height_sigma_per_sqrt_s**2
            next_states.append(flow @ mean)
            next_covariances.append(flow @ cov @ flow.T + noise)
        self.states = np.asarray(next_states)
        self.covariances = np.asarray(next_covariances)
        self.probabilities = joint.sum(axis=0)
        self.timestamp_s = timestamp_s

    def update(self, geometry, view, *, foot_weight=None, foot_height_m=0.0):
        self.predict(view.timestamp_s)
        measurement = view.measurement
        indices = [{"u_c": 0, "v_top": 1, "v_bot": 2}[row] for row in measurement.rows]
        if not indices:
            return False
        left, top, right, bottom = view.bbox_xyxy_px
        observed = np.array([(left + right) / 2, top, bottom])[indices]
        variance = np.full(3, self.config.pixel_sigma**2)
        if measurement.posture == "PRONE":
            variance[0] *= 4
        if measurement.posture == "JUMP":
            variance[1:] *= 4
        if foot_weight is not None:
            variance[0] = max(self.config.pixel_sigma, .10 * (right - left))**2
            variance[2] = max(self.config.pixel_sigma, .05 * (bottom - top))**2 / max(foot_weight, 1e-6)
        noise = np.diag(variance[indices])

        z_foot = foot_height_m * geometry.z_height_sign
        use_foot_center = (
            foot_weight is not None
            or measurement.posture in ("CROUCH", "PRONE", "TOP_OCCLUDED")
        )
        need_head = (1 in indices) or (not use_foot_center)
        has_batch_reproject = hasattr(geometry, "reproject_points")

        def project_batch(states):
            n_pts = len(states)
            if has_batch_reproject:
                foot_pts = np.empty((n_pts, 3), dtype=float)
                foot_pts[:, :2] = states[:, :2]
                foot_pts[:, 2] = z_foot
                if need_head:
                    head_pts = np.empty((n_pts, 3), dtype=float)
                    head_pts[:, :2] = states[:, :2]
                    head_pts[:, 2] = (foot_height_m + states[:, 4]) * geometry.z_height_sign
                    both = geometry.reproject_points(view.camera_id, np.vstack((foot_pts, head_pts)))
                    foot_uv = both[:n_pts]
                    head_uv = both[n_pts:]
                else:
                    foot_uv = geometry.reproject_points(view.camera_id, foot_pts)
                    head_uv = None
            else:
                foot_uv = np.array([
                    geometry.reproject_point(view.camera_id, (s[0], s[1], z_foot))
                    for s in states
                ], dtype=float)
                head_uv = (
                    np.array([
                        geometry.reproject_point(
                            view.camera_id,
                            (s[0], s[1], (foot_height_m + s[4]) * geometry.z_height_sign),
                        )
                        for s in states
                    ], dtype=float)
                    if need_head else None
                )

            if use_foot_center:
                center = foot_uv[:, 0]
            elif measurement.posture == "BOT_OCCLUDED":
                visible = np.clip((bottom - top) / np.maximum(np.abs(foot_uv[:, 1] - head_uv[:, 1]), 1.0), 0.0, 1.0)
                center = head_uv[:, 0] + visible * (foot_uv[:, 0] - head_uv[:, 0]) / 2.0
            else:
                center = (head_uv[:, 0] + foot_uv[:, 0]) / 2.0

            if indices == [0, 2]:
                return np.column_stack((center, foot_uv[:, 1]))
            cols = np.column_stack((
                center,
                head_uv[:, 1] if head_uv is not None else np.zeros(n_pts),
                foot_uv[:, 1],
            ))
            return cols[:, indices]

        results, log_likelihood = [], []
        supported = False
        frozen_height = self.estimate[0][4]
        for mean, cov in zip(self.states, self.covariances):
            spread = np.linalg.cholesky(_covariance(cov)).T * np.sqrt(5)
            offsets = np.vstack((spread, -spread))
            pixels = project_batch(mean + offsets)
            if not np.isfinite(pixels).all():
                return False
            residual = observed - pixels.mean(axis=0)
            centered = pixels - pixels.mean(axis=0)
            pixel_cov = centered.T @ centered / len(offsets)
            cross = offsets.T @ centered / len(offsets)
            effective_noise = noise.copy()
            top_supported = True
            if foot_weight is not None and 1 in indices:
                i = indices.index(1)
                ratio = residual[i]**2 / max(pixel_cov[i, i] + noise[i, i], 1e-9)
                effective_noise[i, i] *= 1 + ratio
                top_supported = ratio <= 4
            innovation = pixel_cov + effective_noise
            if len(indices) == 2:
                a00, a01, a10, a11 = innovation[0, 0], innovation[0, 1], innovation[1, 0], innovation[1, 1]
                det = a00 * a11 - a01 * a10
                inv00, inv01, inv10, inv11 = a11 / det, -a01 / det, -a10 / det, a00 / det
                r0, r1 = residual[0], residual[1]
                distance = r0 * (inv00 * r0 + inv01 * r1) + r1 * (inv10 * r0 + inv11 * r1)
                supported |= bool(
                    foot_weight >= .5 if foot_weight is not None
                    else distance <= self.config.robust_gate
                )
                scale = max(1.0, np.sqrt(distance / self.config.robust_gate))
                if scale > 1.0:
                    innovation = pixel_cov + effective_noise * scale
                    a00, a01, a10, a11 = innovation[0, 0], innovation[0, 1], innovation[1, 0], innovation[1, 1]
                    det = a00 * a11 - a01 * a10
                    inv00, inv01, inv10, inv11 = a11 / det, -a01 / det, -a10 / det, a00 / det
                    distance = r0 * (inv00 * r0 + inv01 * r1) + r1 * (inv10 * r0 + inv11 * r1)
                inv_inn = np.array([[inv00, inv01], [inv10, inv11]])
                gain = cross @ inv_inn
                ll = -0.5 * (np.log(det) + distance)
            else:
                distance = residual @ np.linalg.solve(innovation, residual)
                supported |= bool(
                    foot_weight >= .5 if foot_weight is not None
                    else distance <= self.config.robust_gate and len(indices) >= 2
                )
                innovation = pixel_cov + effective_noise * max(1, np.sqrt(distance / self.config.robust_gate))
                gain = np.linalg.solve(innovation, cross.T).T
                ll = -0.5 * (
                    np.linalg.slogdet(innovation)[1] + residual @ np.linalg.solve(innovation, residual)
                )
            if not measurement.learn_height or not top_supported:
                gain[4] = 0
            updated = mean + gain @ residual
            if not measurement.learn_height or not top_supported:
                updated[4] = frozen_height
            posterior = cov - gain @ cross.T - cross @ gain.T + gain @ innovation @ gain.T
            results.append((updated, _covariance(posterior)))
            log_likelihood.append(ll)
        self.states, self.covariances = map(np.asarray, zip(*results))
        w0 = np.log(max(float(self.probabilities[0]), 1e-12)) + log_likelihood[0]
        w1 = np.log(max(float(self.probabilities[1]), 1e-12)) + log_likelihood[1]
        w_max = w0 if w0 >= w1 else w1
        p0 = np.exp(w0 - w_max)
        p1 = np.exp(w1 - w_max)
        p_sum = p0 + p1
        self.probabilities = np.array([p0 / p_sum, p1 / p_sum])
        if measurement.posture == "PRONE" and self.probabilities[1] < 0.5:
            self.probabilities[:] = 0.5
        return supported
