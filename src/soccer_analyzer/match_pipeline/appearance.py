"""Player crop selection (temporal stratification + goal-action focus) and CIE-LAB fallback."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .schema import AppearanceSample


@dataclass(frozen=True)
class CropObservation:
    """Metadata for one candidate player crop (image optional until materialized)."""

    frame_idx: int
    timestamp_s: float
    camera_id: str
    box_xyxy: tuple[float, float, float, float]
    box_height_px: float
    sharpness: float = 100.0
    max_other_iou: float = 0.0
    ball_to_goal_m: float | None = None

    @property
    def quality(self) -> float:
        occ_pen = 0.25 if self.max_other_iou > 0.05 else 1.0
        return occ_pen * self.box_height_px * float(np.sqrt(max(self.sharpness, 1.0)))


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute 2D IoU between two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(area_a + area_b - inter, 1e-6))


def extract_padded_player_crop(
    image_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float] | np.ndarray,
    *,
    pad_x: float = 0.20,
    pad_y: float = 0.10,
    min_box_h: float = 40.0,
) -> np.ndarray | None:
    """Crop full player with padding so hands/gloves and bib stay intact for VLM analysis."""
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = x2 - x1, y2 - y1
    if bh < min_box_h or bw < 12.0:
        return None
    px1 = max(0, int(round(x1 - pad_x * bw)))
    py1 = max(0, int(round(y1 - pad_y * bh)))
    px2 = min(w_img, int(round(x2 + pad_x * bw)))
    py2 = min(h_img, int(round(y2 + pad_y * bh)))
    if px2 - px1 < 12 or py2 - py1 < 20:
        return None
    return image_bgr[py1:py2, px1:px2]


def crop_sharpness_score(crop_bgr: np.ndarray) -> float:
    """Laplacian variance sharpness score used to rank candidate player crops."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_stratified_crops(
    observations: list[CropObservation],
    *,
    num_crops: int = 4,
    exclude_frames: set[int] | None = None,
    min_frame_gap: int = 25,
    prefer_goal_action: bool = False,
    goal_action_dist_m: float = 12.0,
) -> list[CropObservation]:
    """Select ``num_crops`` well-spaced, high-quality crops spread across the full track timeline.

    Avoids consecutive frames (`min_frame_gap`) and skips already-used `exclude_frames`
    so progressive rounds inspect genuinely new moments and poses.
    """
    excluded = exclude_frames or set()
    pool = [o for o in observations if o.frame_idx not in excluded]
    if not pool:
        return []
    pool.sort(key=lambda o: o.frame_idx)

    # When searching for goalkeeper gloves, prioritize moments when the ball is near the goal
    if prefer_goal_action:
        action_pool = [
            o for o in pool
            if o.ball_to_goal_m is not None and o.ball_to_goal_m <= goal_action_dist_m
        ]
        if len(action_pool) >= num_crops:
            pool = action_pool

    if len(pool) <= num_crops:
        chosen: list[CropObservation] = []
        for o in sorted(pool, key=lambda item: -item.quality):
            if all(abs(o.frame_idx - c.frame_idx) >= min_frame_gap for c in chosen):
                chosen.append(o)
        return sorted(chosen, key=lambda o: o.frame_idx)

    t_min = pool[0].timestamp_s
    t_max = pool[-1].timestamp_s
    if t_max - t_min < 1e-3:
        best = max(pool, key=lambda o: o.quality)
        return [best]

    # Partition timeline into `num_crops` equal temporal bins and pick the best crop per bin
    edges = np.linspace(t_min, t_max, num_crops + 1)
    selected: list[CropObservation] = []
    for b in range(num_crops):
        lo, hi = float(edges[b]), float(edges[b + 1])
        in_bin = [
            o for o in pool
            if (lo <= o.timestamp_s <= hi if b == num_crops - 1 else lo <= o.timestamp_s < hi)
        ]
        if not in_bin:
            continue
        in_bin.sort(key=lambda o: -o.quality)
        for cand in in_bin:
            if all(abs(cand.frame_idx - s.frame_idx) >= min_frame_gap for s in selected):
                selected.append(cand)
                break

    # Backfill from remaining highest-quality well-spaced frames if any bin was empty
    if len(selected) < num_crops:
        for cand in sorted(pool, key=lambda o: -o.quality):
            if cand in selected:
                continue
            if all(abs(cand.frame_idx - s.frame_idx) >= min_frame_gap for s in selected):
                selected.append(cand)
                if len(selected) >= num_crops:
                    break

    return sorted(selected, key=lambda o: o.frame_idx)


def extract_torso_lab(
    image_bgr: np.ndarray,
    box_xyxy: tuple[float, float, float, float] | np.ndarray,
    *,
    min_box_h: float = 24.0,
    min_box_w: float = 12.0,
) -> tuple[tuple[float, float, float], float] | None:
    """Extract a grass-masked upper-torso CIE-LAB signature from a player bounding box."""
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = x2 - x1
    bh = y2 - y1
    if bh < min_box_h or bw < min_box_w:
        return None

    tx1 = max(0, int(round(x1 + 0.25 * bw)))
    tx2 = min(w_img, int(round(x1 + 0.75 * bw)))
    ty1 = max(0, int(round(y1 + 0.18 * bh)))
    ty2 = min(h_img, int(round(y1 + 0.52 * bh)))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None

    crop = image_bgr[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35)
    keep = ~green

    lab_u8 = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pixels = lab_u8[keep] if int(keep.sum()) >= max(8, int(0.15 * keep.size)) else lab_u8.reshape(-1, 3)

    L = float(np.median(pixels[:, 0])) * (100.0 / 255.0)
    a = float(np.median(pixels[:, 1])) - 128.0
    b = float(np.median(pixels[:, 2])) - 128.0
    return (L, a, b), float(bh)


def lab_distance(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> float:
    """Euclidean CIE76 Delta-E distance in standard CIE-LAB space."""
    d0 = c1[0] - c2[0]
    d1 = c1[1] - c2[1]
    d2 = c1[2] - c2[2]
    return float(np.sqrt(d0 * d0 + d1 * d1 + d2 * d2))


def aggregate_track_lab(
    samples: list[AppearanceSample],
) -> tuple[float, float, float] | None:
    """Compute a robust weighted median CIE-LAB signature across a track's samples."""
    if not samples:
        return None
    labs = np.asarray([s.lab for s in samples], dtype=float)
    weights = np.asarray([max(float(s.weight), 1e-3) for s in samples], dtype=float)

    def _weighted_median(vals: np.ndarray, w: np.ndarray) -> float:
        order = np.argsort(vals)
        v_sorted = vals[order]
        w_sorted = w[order]
        cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
        idx = int(np.searchsorted(cdf, 0.5))
        return float(v_sorted[min(idx, len(v_sorted) - 1)])

    return (
        _weighted_median(labs[:, 0], weights),
        _weighted_median(labs[:, 1], weights),
        _weighted_median(labs[:, 2], weights),
    )
