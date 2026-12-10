"""Smart camera selection and critically-damped 4K-to-1080p Virtual PTZ event clip cutter."""

from __future__ import annotations

import math
import cv2
import numpy as np


def select_best_camera(
    geometry,
    world_xyz: tuple[float, float, float],
    cameras: tuple[str, str] = ("cam1", "cam2"),
) -> str:
    """Select whichever calibrated camera is physically closer to ``world_xyz``."""
    pt = np.asarray(world_xyz, dtype=float)
    best_cam = cameras[0]
    best_dist = 1e9
    for cam in cameras:
        model = geometry.models.get(cam)
        if model is None:
            continue
        c = np.asarray(model.camera_center_world, dtype=float)
        d = float(np.linalg.norm(pt[:2] - c[:2]))
        if d < best_dist:
            best_dist = d
            best_cam = cam
    return best_cam


class VirtualPTZCamera:
    """Critically-damped 4K -> 1080p Virtual PTZ cropper that smoothly follows the ball/action."""

    def __init__(
        self,
        *,
        src_size: tuple[int, int] = (3840, 2160),
        out_size: tuple[int, int] = (1920, 1080),
        zoom: float = 1.65,
        stiffness: float = 18.0,
    ):
        self.src_w, self.src_h = src_size
        self.out_w, self.out_h = out_size
        self.zoom = max(1.0, min(float(zoom), min(self.src_w / self.out_w, self.src_h / self.out_h) * 2.0))
        self.stiffness = float(stiffness)
        self.damping = 2.0 * math.sqrt(self.stiffness)  # critically damped
        self._cx = self.src_w * 0.5
        self._cy = self.src_h * 0.5
        self._vx = 0.0
        self._vy = 0.0
        self._initialized = False

    def crop_rect(self, target_xy: tuple[float, float] | None, *, dt: float = 1.0 / 25.0) -> tuple[int, int, int, int]:
        """Advance damped camera state toward ``target_xy`` and return clamped ``(x1, y1, x2, y2)``."""
        crop_w = int(round(self.src_w / self.zoom))
        crop_h = int(round(self.src_h / self.zoom))
        crop_w = min(crop_w, self.src_w)
        crop_h = min(crop_h, self.src_h)

        if target_xy is not None and np.all(np.isfinite(target_xy)):
            tx, ty = float(target_xy[0]), float(target_xy[1])
            if not self._initialized:
                self._cx, self._cy = tx, ty
                self._initialized = True
            else:
                ax = self.stiffness * (tx - self._cx) - self.damping * self._vx
                ay = self.stiffness * (ty - self._cy) - self.damping * self._vy
                self._vx += ax * dt
                self._vy += ay * dt
                self._cx += self._vx * dt
                self._cy += self._vy * dt

        half_w = crop_w * 0.5
        half_h = crop_h * 0.5
        cx = max(half_w, min(self.src_w - half_w, self._cx))
        cy = max(half_h, min(self.src_h - half_h, self._cy))

        x1 = int(round(cx - half_w))
        y1 = int(round(cy - half_h))
        x1 = max(0, min(self.src_w - crop_w, x1))
        y1 = max(0, min(self.src_h - crop_h, y1))
        return x1, y1, x1 + crop_w, y1 + crop_h

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        target_xy: tuple[float, float] | None,
        *,
        dt: float = 1.0 / 25.0,
        badge_text: str | None = None,
    ) -> np.ndarray:
        """Crop 4K frame via Virtual PTZ, resize to ``out_size``, and optionally draw a broadcast badge."""
        x1, y1, x2, y2 = self.crop_rect(target_xy, dt=dt)
        crop = frame_bgr[y1:y2, x1:x2]
        out = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        if badge_text:
            cv2.rectangle(out, (24, 20), (24 + 14 * len(badge_text) + 32, 66), (18, 22, 30), -1)
            cv2.rectangle(out, (24, 20), (24 + 14 * len(badge_text) + 32, 66), (60, 225, 255), 2)
            cv2.putText(out, badge_text, (40, 52), cv2.FONT_HERSHEY_DUPLEX, 0.75, (248, 248, 248), 2, cv2.LINE_AA)
        return out
