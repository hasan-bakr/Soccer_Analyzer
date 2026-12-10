"""Studio-grade VFX & kinetic animation engine: anime flame trails, 3D goal-plane CV flash, pass ripples, and spring easers."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Design tokens (Night Stadium Telemetry x Kinetic Ignition)
HEX_NIGHT_INK = (13, 19, 33)         # #0D1321 (RGB)
HEX_FLOODLIGHT = (22, 32, 51)        # #162033 (RGB)
HEX_HAIRLINE = (39, 54, 82)          # #273652 (RGB)
HEX_ELECTRIC_SKY = (56, 189, 248)    # #38BDF8 (RGB) - Team Blue
HEX_SIGNAL_RED = (251, 77, 61)       # #FB4D3D (RGB) - Team Red
HEX_IGNITION_AMBER = (255, 159, 28)  # #FF9F1C (RGB) - Flame / GK
HEX_IGNITION_CORE = (255, 243, 176)  # #FFF3B0 (RGB) - White-hot core
HEX_TEXT_MAIN = (244, 247, 251)      # #F4F7FB (RGB)
HEX_TEXT_MUTED = (148, 163, 184)     # #94A3B8 (RGB)
HEX_GREEN_OK = (34, 197, 94)         # #22C55E (RGB)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    """Spring-overshoot easing for the arcade High-Striker shot power gauge."""
    t = max(0.0, min(1.0, float(t)))
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + overshoot * ((t - 1.0) ** 2)


class FontRegistry:
    """Cached TrueType font loader with crisp European broadcast & telemetry defaults."""

    _CANDIDATES = {
        "display": [
            "assets/fonts/BarlowCondensed-Bold.ttf",
            "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Bold.otf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "display_italic": [
            "assets/fonts/BarlowCondensed-ExtraBoldItalic.ttf",
            "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-BoldOblique.otf",
            "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        ],
        "sans": [
            "assets/fonts/Inter-Medium.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ],
        "sans_bold": [
            "assets/fonts/Inter-SemiBold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ],
        "mono": [
            "assets/fonts/JetBrainsMono-SemiBold.ttf",
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-SemiBold.ttf",
            "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ],
    }

    def __init__(self) -> None:
        self._resolved: dict[str, str | None] = {}
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        for role, paths in self._CANDIDATES.items():
            found = None
            for p in paths:
                if Path(p).exists():
                    found = p
                    break
            self._resolved[role] = found

    def get(self, role: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (role, int(size))
        if key not in self._cache:
            path = self._resolved.get(role)
            if path:
                self._cache[key] = ImageFont.truetype(path, int(size))
            else:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


FONTS = FontRegistry()


@dataclass
class _Spark:
    x: float
    y: float
    vx: float
    vy: float
    age: float
    life: float
    radius: float


class FlameParticleSystem:
    """Deterministic anime-style fiery ball trail & spark particle engine using additive bloom."""

    def __init__(self, *, seed: int = 42, max_sparks: int = 42):
        self._rng = np.random.default_rng(seed)
        self._max_sparks = max_sparks
        self._sparks: list[_Spark] = []

    def step_and_draw(
        self,
        frame_bgr: np.ndarray,
        ball_uv: tuple[float, float] | None,
        trail_uv: list[tuple[float, float]],
        *,
        intensity: float = 0.0,  # 0.0 = off, 0.0..1.0 = fiery anime ignition!
        dt: float = 1.0 / 25.0,
    ) -> np.ndarray:
        """Advance sparks and composite additive multi-layer fire trail onto ``frame_bgr``."""
        h, w = frame_bgr.shape[:2]
        scale = max(0.55, w / 1920.0)

        # Advance existing sparks
        alive: list[_Spark] = []
        for sp in self._sparks:
            sp.age += dt
            if sp.age < sp.life:
                sp.x += sp.vx * dt
                sp.y += sp.vy * dt
                sp.vy -= 48.0 * scale * dt  # thermal upward drift
                sp.vx *= 0.94
                alive.append(sp)
        self._sparks = alive

        # Emit new sparks when ignited
        if intensity > 0.05 and ball_uv is not None and np.all(np.isfinite(ball_uv)):
            bx, by = float(ball_uv[0]), float(ball_uv[1])
            # Estimate reverse flight direction from last 2 trail points
            dvx, dvy = 0.0, 0.0
            if len(trail_uv) >= 2 and np.all(np.isfinite(trail_uv[-2])):
                dvx = float(trail_uv[-2][0] - bx)
                dvy = float(trail_uv[-2][1] - by)
                norm = math.hypot(dvx, dvy)
                if norm > 1e-3:
                    dvx, dvy = dvx / norm, dvy / norm

            n_emit = int(round(4 + 8 * intensity))
            for _ in range(n_emit):
                if len(self._sparks) >= self._max_sparks:
                    break
                spd = float(self._rng.uniform(35.0, 125.0)) * scale
                ang = float(self._rng.uniform(-0.85, 0.85))
                ca, sa = math.cos(ang), math.sin(ang)
                svx = (dvx * ca - dvy * sa) * spd + float(self._rng.normal(0.0, 18.0 * scale))
                svy = (dvx * sa + dvy * ca) * spd - float(self._rng.uniform(10.0, 40.0) * scale)
                self._sparks.append(_Spark(
                    x=bx + float(self._rng.normal(0.0, 3.0 * scale)),
                    y=by + float(self._rng.normal(0.0, 3.0 * scale)),
                    vx=svx,
                    vy=svy,
                    age=0.0,
                    life=float(self._rng.uniform(0.18, 0.42)),
                    radius=float(self._rng.uniform(1.6, 3.8) * scale),
                ))

        if intensity <= 0.05 and not self._sparks:
            return frame_bgr

        glow = np.zeros_like(frame_bgr, dtype=np.uint8)

        # 1. Multi-layer fiery anime ribbon along the ball trail
        if intensity > 0.05 and len(trail_uv) >= 2:
            n_t = len(trail_uv)
            for k in range(n_t - 1):
                if not (np.all(np.isfinite(trail_uv[k])) and np.all(np.isfinite(trail_uv[k + 1]))):
                    continue
                frac = ((k + 1) / n_t) ** 1.35
                p0 = (int(round(trail_uv[k][0])), int(round(trail_uv[k][1])))
                p1 = (int(round(trail_uv[k + 1][0])), int(round(trail_uv[k + 1][1])))
                # Outer crimson aura (BGR)
                c_out = (int(35 * frac * intensity), int(65 * frac * intensity), int(235 * frac * intensity))
                cv2.line(glow, p0, p1, c_out, max(3, int(round((6 + 14 * frac) * scale))), cv2.LINE_AA)
                # Mid ignition orange (BGR)
                c_mid = (int(28 * frac * intensity), int(155 * frac * intensity), int(255 * frac * intensity))
                cv2.line(glow, p0, p1, c_mid, max(2, int(round((3 + 8 * frac) * scale))), cv2.LINE_AA)
                # Inner white-hot core (BGR)
                c_core = (int(175 * frac * intensity), int(242 * frac * intensity), int(255 * frac * intensity))
                cv2.line(glow, p0, p1, c_core, max(1, int(round((1.5 + 3.5 * frac) * scale))), cv2.LINE_AA)

            # Fiery halo around the ball itself
            if ball_uv is not None and np.all(np.isfinite(ball_uv)):
                bc = (int(round(ball_uv[0])), int(round(ball_uv[1])))
                cv2.circle(glow, bc, max(8, int(round(16 * scale * intensity))), (30, 120, 255), -1, cv2.LINE_AA)
                cv2.circle(glow, bc, max(4, int(round(8 * scale * intensity))), (185, 245, 255), -1, cv2.LINE_AA)

        # 2. Glowing spark embers
        for sp in self._sparks:
            alpha = max(0.0, 1.0 - sp.age / sp.life)
            px, py = int(round(sp.x)), int(round(sp.y))
            if 0 <= px < w and 0 <= py < h:
                col = (int(90 * alpha), int(200 * alpha), int(255 * alpha))
                cv2.circle(glow, (px, py), max(1, int(round(sp.radius * alpha))), col, -1, cv2.LINE_AA)

        # Smooth Gaussian bloom + additive composite (authentic anime energy glow)
        ksize = max(5, int(round(11 * scale)) | 1)
        bloom = cv2.GaussianBlur(glow, (ksize, ksize), 0)
        combined = cv2.add(glow, bloom)
        return cv2.add(frame_bgr, combined)


def draw_goal_plane_cv_flash(
    frame_bgr: np.ndarray,
    geometry,
    camera_id: str,
    goal_plane,
    hit_xyz: tuple[float, float, float],
    speed_kmh: float,
    *,
    progress: float,  # 0.0 -> 1.0 over ~1.1s
    coord_scale: float = 1.0,
) -> np.ndarray:
    """Project calibrated 3D goal mouth wireframe + CV crossing crosshair onto camera on a goal."""
    if not (0.0 <= progress <= 1.0):
        return frame_bgr
    pulse = math.sin(math.pi * progress) ** 0.7
    if pulse <= 0.05:
        return frame_bgr

    z_sign = float(getattr(geometry, "z_height_sign", 1.0))
    # Build 4 corners of the calibrated 3D goal mouth in order (bottom-L, top-L, top-R, bottom-R)
    gx = goal_plane.x_mean
    corners_3d = np.array([
        [gx, goal_plane.y_min, 0.0],
        [gx, goal_plane.y_min, goal_plane.z_max * z_sign],
        [gx, goal_plane.y_max, goal_plane.z_max * z_sign],
        [gx, goal_plane.y_max, 0.0],
    ], dtype=float)
    uv = np.asarray(geometry.reproject_points(camera_id, corners_3d), dtype=float) * coord_scale
    if not np.all(np.isfinite(uv)):
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    scale = max(0.55, w / 1920.0)
    poly = np.round(uv).astype(np.int32)
    glow = np.zeros_like(frame_bgr, dtype=np.uint8)

    # Translucent golden laser plane fill + crisp wireframe border
    fill_col = (int(40 * pulse), int(155 * pulse), int(255 * pulse))
    cv2.fillConvexPoly(glow, poly, fill_col)
    out = cv2.addWeighted(frame_bgr, 1.0, glow, 0.28 * pulse, 0.0)
    cv2.polylines(out, [poly], True, (170, 240, 255), max(2, int(round(3.0 * scale))), cv2.LINE_AA)

    # Exact 3D crossing crosshair
    hit_w = np.array([[hit_xyz[0], hit_xyz[1], hit_xyz[2] * z_sign]], dtype=float)
    hit_uv = (np.asarray(geometry.reproject_points(camera_id, hit_w), dtype=float) * coord_scale)[0]
    if np.all(np.isfinite(hit_uv)):
        hx, hy = int(round(hit_uv[0])), int(round(hit_uv[1]))
        if 0 <= hx < w and 0 <= hy < h:
            r = int(round((10 + 18 * progress) * scale))
            cv2.circle(out, (hx, hy), r, (160, 240, 255), max(2, int(round(2.0 * scale))), cv2.LINE_AA)
            cv2.line(out, (hx - r - 4, hy), (hx + r + 4, hy), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(out, (hx, hy - r - 4), (hx, hy + r + 4), (255, 255, 255), 1, cv2.LINE_AA)

            # Crisp CV telemetry pill proving true 3D goal-plane intersection
            pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
            draw = ImageDraw.Draw(pil)
            txt = f"3D GOAL PLANE  X:{hit_xyz[0]:.2f}m  Z:{hit_xyz[2]:.2f}m  {speed_kmh:.0f} km/h"
            f_mono = FONTS.get("mono", max(11, int(round(13 * scale))))
            bb = draw.textbbox((0, 0), txt, font=f_mono)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            px = max(10, min(w - tw - 24, hx - tw // 2))
            py = max(10, hy - r - th - 16)
            draw.rounded_rectangle(
                [px - 8, py - 5, px + tw + 8, py + th + 6],
                radius=6,
                fill=(13, 19, 33, int(225 * pulse)),
                outline=(255, 190, 50, int(255 * pulse)),
                width=2,
            )
            draw.text((px, py), txt, font=f_mono, fill=(255, 243, 176, int(255 * pulse)))
            out = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    return out


def draw_pass_kinetic_arc(
    frame_bgr: np.ndarray,
    geometry,
    camera_id: str,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    distance_m: float,
    team_id: str,
    *,
    progress: float,  # 0.0 -> 1.0 over 0.65s
    coord_scale: float = 1.0,
) -> np.ndarray:
    """Draw glowing curved ground pass arc + expanding receiver lock-on ripple on camera."""
    if not (0.0 <= progress <= 1.0):
        return frame_bgr
    alpha = (1.0 - progress) ** 1.2
    if alpha <= 0.05:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    scale = max(0.55, w / 1920.0)
    rgb = HEX_ELECTRIC_SKY if team_id == "team_a" else HEX_SIGNAL_RED
    bgr = (rgb[2], rgb[1], rgb[0])

    # Curved 3D ground arc from passer to receiver
    ts = np.linspace(0.0, 1.0, 16)
    pts3d = np.column_stack([
        start_xy[0] + ts * (end_xy[0] - start_xy[0]),
        start_xy[1] + ts * (end_xy[1] - start_xy[1]),
        np.zeros_like(ts),
    ])
    uv = np.asarray(geometry.reproject_points(camera_id, pts3d), dtype=float) * coord_scale
    if not np.all(np.isfinite(uv)):
        return frame_bgr

    glow = np.zeros_like(frame_bgr, dtype=np.uint8)
    pts_i = np.round(uv).astype(np.int32)
    c_line = (int(bgr[0] * alpha), int(bgr[1] * alpha), int(bgr[2] * alpha))
    cv2.polylines(glow, [pts_i], False, c_line, max(2, int(round(3.0 * scale))), cv2.LINE_AA)

    # Expanding radar lock-on ripple ring under receiver's feet
    r_m = 0.55 + 0.95 * ease_out_cubic(progress)
    angs = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    ring3d = np.column_stack([end_xy[0] + r_m * np.cos(angs), end_xy[1] + r_m * np.sin(angs), np.zeros_like(angs)])
    ruv = np.asarray(geometry.reproject_points(camera_id, ring3d), dtype=float) * coord_scale
    if np.all(np.isfinite(ruv)):
        cv2.polylines(glow, [np.round(ruv).astype(np.int32)], True, c_line, max(2, int(round(2.5 * scale))), cv2.LINE_AA)

    out = cv2.add(frame_bgr, glow)
    # Subtle fading distance badge near the midpoint
    mid_uv = uv[len(uv) // 2]
    mx, my = int(round(mid_uv[0])), int(round(mid_uv[1]))
    if 20 < mx < w - 50 and 20 < my < h - 20 and alpha > 0.25:
        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
        draw = ImageDraw.Draw(pil)
        txt = f"{distance_m:.1f}m"
        f_m = FONTS.get("mono", max(10, int(round(11 * scale))))
        bb = draw.textbbox((0, 0), txt, font=f_m)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.rounded_rectangle(
            [mx - tw // 2 - 5, my - th - 4, mx + tw // 2 + 5, my + 3],
            radius=4,
            fill=(13, 19, 33, int(190 * alpha)),
            outline=(*rgb, int(220 * alpha)),
            width=1,
        )
        draw.text((mx - tw // 2, my - th - 2), txt, font=f_m, fill=(244, 247, 251, int(245 * alpha)))
        out = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    return out


def draw_shot_telemetry_callout(
    frame_bgr: np.ndarray,
    ball_uv: tuple[float, float] | None,
    *,
    speed_kmh: float,
    shooter_label: str,
    team_id: str,
    distance_m: float,
    outcome: str = "off_target",
    progress: float = 0.35,
    scale: float = 1.0,
) -> np.ndarray:
    """Draw a minimal optical-radar leader-line shot speed callout near the flying ball.

    Avoids heavy chrome: 1px team-colored leader line + crisp numeric speed + plain outcome cue.
    """
    if ball_uv is None or not (0.0 <= progress <= 1.0):
        return frame_bgr
    bx, by = float(ball_uv[0]), float(ball_uv[1])
    h, w = frame_bgr.shape[:2]
    if not (8.0 <= bx <= w - 8.0 and 8.0 <= by <= h - 8.0):
        return frame_bgr

    if progress < 0.16:
        alpha = ease_out_cubic(progress / 0.16)
    elif progress > 0.78:
        alpha = max(0.0, 1.0 - (progress - 0.78) / 0.22)
    else:
        alpha = 1.0
    if alpha <= 0.03:
        return frame_bgr

    team_rgb = HEX_ELECTRIC_SKY if team_id == "team_a" else HEX_SIGNAL_RED
    status_rgb = HEX_GREEN_OK if outcome == "on_target" else HEX_IGNITION_AMBER
    a_u8 = int(round(235 * alpha))

    # Choose leader direction so the callout never clips the frame edge
    go_right = bx < (w * 0.68)
    go_up = by > (h * 0.26)
    dx_diag = int(round((28 if go_right else -28) * scale))
    dy_diag = int(round((-26 if go_up else 26) * scale))

    p0 = (int(round(bx)), int(round(by)))
    p1 = (p0[0] + dx_diag, p0[1] + dy_diag)

    pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    f_num = FONTS.get("display", max(18, int(round(26 * scale))))
    f_unit = FONTS.get("sans_bold", max(10, int(round(12 * scale))))
    f_sub = FONTS.get("sans", max(10, int(round(12 * scale))))

    num_txt = f"{speed_kmh:.1f}"
    unit_txt = "km/h"
    sub_txt = f"{shooter_label}  {distance_m:.1f}m" if shooter_label else f"{distance_m:.1f}m"

    bb_n = draw.textbbox((0, 0), num_txt, font=f_num)
    bb_u = draw.textbbox((0, 0), unit_txt, font=f_unit)
    bb_s = draw.textbbox((0, 0), sub_txt, font=f_sub)
    nw, nh = bb_n[2] - bb_n[0], bb_n[3] - bb_n[1]
    uw = bb_u[2] - bb_u[0]
    sw, sh = bb_s[2] - bb_s[0], bb_s[3] - bb_s[1]

    pad_x = int(round(10 * scale))
    pad_y = int(round(6 * scale))
    card_w = max(nw + uw + int(round(6 * scale)), sw) + 2 * pad_x + 4
    card_h = nh + sh + 2 * pad_y + int(round(4 * scale))

    if go_right:
        cx1 = p1[0]
        cx2 = min(w - 8, cx1 + card_w)
        cx1 = max(8, cx2 - card_w)
        p_join = (cx1, p1[1])
    else:
        cx2 = p1[0]
        cx1 = max(8, cx2 - card_w)
        cx2 = min(w - 8, cx1 + card_w)
        p_join = (cx2, p1[1])

    cy1 = max(8, min(h - card_h - 8, p1[1] - card_h // 2))
    cy2 = cy1 + card_h

    # Subtle optical lock ring around ball + crisp 1px leader line
    r_lock = max(7, int(round(11 * scale)))
    draw.ellipse([p0[0] - r_lock, p0[1] - r_lock, p0[0] + r_lock, p0[1] + r_lock],
                 outline=(*team_rgb, int(round(210 * alpha))), width=max(1, int(round(1.6 * scale))))
    draw.line([p0, p_join], fill=(*team_rgb, int(round(205 * alpha))), width=max(1, int(round(1.5 * scale))))

    # Clean Night Stadium telemetry plate with a 3px status edge (no rounded-SaaS shadow)
    draw.rectangle([cx1, cy1, cx2, cy2], fill=(*HEX_NIGHT_INK, int(round(205 * alpha))),
                   outline=(*HEX_HAIRLINE, int(round(180 * alpha))), width=1)
    draw.rectangle([cx1, cy1, cx1 + 3, cy2], fill=(*status_rgb, a_u8))

    tx = cx1 + 3 + pad_x
    ty = cy1 + pad_y - 2
    draw.text((tx, ty), num_txt, font=f_num, fill=(*HEX_TEXT_MAIN, a_u8))
    draw.text((tx + nw + int(round(5 * scale)), ty + max(2, nh - int(round(14 * scale)))),
              unit_txt, font=f_unit, fill=(*status_rgb, a_u8))
    draw.text((tx, ty + nh + int(round(4 * scale))), sub_txt, font=f_sub, fill=(*HEX_TEXT_MUTED, a_u8))

    merged = Image.alpha_composite(pil, ov).convert("RGB")
    return cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)


@dataclass
class BoardAnimationState:
    """Tracks smooth spring-eased bars, reactive shimmers, +1 deltas, High-Striker gauge, shot card & GOOOL! sweep."""

    fps: float = 25.0
    smooth_vals: dict[str, float] = field(default_factory=dict)
    prev_ints: dict[str, int] = field(default_factory=dict)
    shimmer_t: dict[str, float] = field(default_factory=dict)  # remaining seconds for bar shimmer
    delta_t: dict[str, float] = field(default_factory=dict)    # remaining seconds for +1 floating tick
    shot_strike_t: dict[str, float] = field(default_factory=lambda: {"team_a": 0.0, "team_b": 0.0})
    shot_strike_speed: dict[str, float] = field(default_factory=lambda: {"team_a": 0.0, "team_b": 0.0})
    score_pulse_t: dict[str, float] = field(default_factory=lambda: {"team_a": 0.0, "team_b": 0.0})
    shot_banner_t: float = 0.0
    shot_banner_info: dict[str, Any] = field(default_factory=dict)
    goal_banner_t: float = 0.0
    goal_banner_info: dict[str, Any] = field(default_factory=dict)
    clock_phase: float = 0.0

    def step(
        self,
        frame_stat: dict[str, Any],
        *,
        goal_event: dict[str, Any] | None = None,
        shot_event: dict[str, Any] | None = None,
    ) -> None:
        dt = 1.0 / max(self.fps, 1.0)
        self.clock_phase += dt

        # Decay active timers
        for d in (self.shimmer_t, self.delta_t, self.shot_strike_t, self.score_pulse_t):
            for k in list(d.keys()):
                d[k] = max(0.0, d[k] - dt)
        self.shot_banner_t = max(0.0, self.shot_banner_t - dt)
        self.goal_banner_t = max(0.0, self.goal_banner_t - dt)

        # Detect increments to trigger reactive shimmers, +1 pass ticks, High-Striker shot strikes, and score pulse
        def _check_inc(key: str, val: int, shimmer_s: float = 0.65, delta: bool = False) -> bool:
            prev = self.prev_ints.get(key)
            self.prev_ints[key] = val
            if prev is not None and val > prev:
                self.shimmer_t[key] = shimmer_s
                if delta:
                    self.delta_t[key] = 0.75
                return True
            return False

        for t in ("team_a", "team_b"):
            _check_inc(f"pass_{t}", int(frame_stat.get("passes_completed", {}).get(t, 0)), delta=True)
            _check_inc(f"inter_{t}", int(frame_stat.get("interceptions", {}).get(t, 0)))
            _check_inc(f"off_{t}", int(frame_stat.get("offsides", {}).get(t, 0)))
            if _check_inc(f"shot_{t}", int(frame_stat.get("shots", {}).get(t, 0)), shimmer_s=0.90):
                spd = float(frame_stat.get("top_shot_kmh", {}).get(t, {}).get("speed_kmh", 0.0))
                self.shot_strike_t[t] = 1.60
                self.shot_strike_speed[t] = max(spd, 25.0)
            if _check_inc(f"score_{t}", int(frame_stat.get("score", {}).get(t, 0)), shimmer_s=1.20):
                self.score_pulse_t[t] = 0.85

        if shot_event is not None and shot_event.get("outcome") != "goal":
            t_id = str(shot_event.get("team_id", "team_a"))
            s_spd = float(shot_event.get("speed_kmh", 0.0))
            if t_id in self.shot_strike_t and s_spd > 0.0:
                self.shot_strike_t[t_id] = 1.60
                self.shot_strike_speed[t_id] = s_spd
            if self.goal_banner_t <= 0.02:
                self.shot_banner_t = 1.75
                self.shot_banner_info = dict(shot_event)

        if goal_event is not None:
            self.shot_banner_t = 0.0
            self.goal_banner_t = 2.80
            self.goal_banner_info = dict(goal_event)

    def ease_value(self, key: str, target: float, *, speed: float = 0.28) -> float:
        cur = self.smooth_vals.get(key, target)
        nxt = cur + speed * (target - cur)
        self.smooth_vals[key] = nxt
        return nxt
