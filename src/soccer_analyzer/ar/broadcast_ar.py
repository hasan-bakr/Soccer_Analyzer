"""Calibrated 4K Broadcast AR overlays, kinetic VFX, VAR SAOT offside, 3D board, and Pillow TTF stats board."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..match_pipeline.schema import OffsideCheck, PitchGeometry
from .pitch_control import PassingLane, PitchControlGrid
from .vfx_engine import (
    FONTS,
    HEX_ELECTRIC_SKY,
    HEX_FLOODLIGHT,
    HEX_GREEN_OK,
    HEX_HAIRLINE,
    HEX_IGNITION_AMBER,
    HEX_IGNITION_CORE,
    HEX_NIGHT_INK,
    HEX_SIGNAL_RED,
    HEX_TEXT_MAIN,
    HEX_TEXT_MUTED,
    BoardAnimationState,
    FlameParticleSystem,
    draw_goal_plane_cv_flash,
    draw_pass_kinetic_arc,
    draw_shot_telemetry_callout,
    ease_out_back,
    ease_out_cubic,
)

# High-contrast broadcast BGR colors (matching Night Stadium Telemetry tokens)
TEAM_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "team_a": (HEX_ELECTRIC_SKY[2], HEX_ELECTRIC_SKY[1], HEX_ELECTRIC_SKY[0]),
    "team_b": (HEX_SIGNAL_RED[2], HEX_SIGNAL_RED[1], HEX_SIGNAL_RED[0]),
    "unknown": (175, 185, 198),
}
GK_ACCENT_BGR = (HEX_IGNITION_AMBER[2], HEX_IGNITION_AMBER[1], HEX_IGNITION_AMBER[0])


def grass_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Fast boolean mask of turf pixels so optional turf overlays blend underneath players."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    return (
        (hsv[:, :, 0] >= 28)
        & (hsv[:, :, 0] <= 98)
        & (hsv[:, :, 1] >= 22)
        & (hsv[:, :, 2] >= 28)
        & (hsv[:, :, 2] <= 235)
    )


def _project_3d(geometry, camera_id: str, pts_xyz: np.ndarray, coord_scale: float = 1.0) -> np.ndarray:
    """Project (N, 3) world metric points into camera pixel coordinates using calibrated lens model."""
    pts = np.asarray(pts_xyz, dtype=float).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    world = pts.copy()
    z_sign = float(getattr(geometry, "z_height_sign", 1.0))
    world[:, 2] = pts[:, 2] * z_sign
    uv = np.asarray(geometry.reproject_points(camera_id, world), dtype=float)
    if coord_scale != 1.0:
        uv = uv * coord_scale
    return uv


def _draw_pitch_control_overlay(
    overlay: np.ndarray,
    geometry,
    camera_id: str,
    grid: PitchControlGrid,
    *,
    step: int = 2,
    coord_scale: float = 1.0,
) -> None:
    """Project coarse Pitch Control quads onto the calibrated ground plane (Z = 0)."""
    h, w = overlay.shape[:2]
    ny, nx = grid.prob_team_a.shape
    xs, ys = grid.xs, grid.ys
    yi = np.arange(0, ny - 1, step)
    xi = np.arange(0, nx - 1, step)
    if len(yi) == 0 or len(xi) == 0:
        return

    gx, gy = np.meshgrid(xs, ys)
    pts3d = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=float)])
    uv = _project_3d(geometry, camera_id, pts3d, coord_scale=coord_scale).reshape(ny, nx, 2)
    col_a = np.array(TEAM_COLORS_BGR["team_a"], dtype=float)
    col_b = np.array(TEAM_COLORS_BGR["team_b"], dtype=float)

    for r in yi:
        r2 = min(r + step, ny - 1)
        for c in xi:
            c2 = min(c + step, nx - 1)
            p = float(grid.prob_team_a[r, c])
            if abs(p - 0.5) < 0.14:
                continue
            quad = np.array([uv[r, c], uv[r, c2], uv[r2, c2], uv[r2, c]], dtype=np.float32)
            if not np.all(np.isfinite(quad)):
                continue
            if np.max(quad[:, 0]) < -50 or np.min(quad[:, 0]) > w + 50:
                continue
            if np.max(quad[:, 1]) < -50 or np.min(quad[:, 1]) > h + 50:
                continue
            col = col_a if p > 0.5 else col_b
            cv2.fillConvexPoly(overlay, np.round(quad).astype(np.int32), tuple(int(v) for v in col))


def draw_broadcast_ar_camera(
    frame_bgr: np.ndarray,
    geometry,
    camera_id: str,
    players_frame: list[dict],
    *,
    ball_xyz: tuple[float, float, float] | None = None,
    ball_speed_kmh: float = 0.0,
    ball_trail_xyz: list[tuple[float, float, float]] | None = None,
    passing_lanes: list[PassingLane] | None = None,
    pitch_control: PitchControlGrid | None = None,
    offside_check: OffsideCheck | None = None,
    pitch: PitchGeometry | None = None,
    use_grass_keying: bool = True,
    coord_scale: float = 1.0,
    flame_system: FlameParticleSystem | None = None,
    flame_intensity: float = 0.0,
    goal_flash: dict[str, Any] | None = None,
    pass_arcs: list[dict[str, Any]] | None = None,
    shot_callout: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render calibrated 3D Broadcast AR + anime flame VFX + CV goal-plane flash onto a camera frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.55, w / 1920.0)
    gmask = grass_mask(out) if (use_grass_keying and (pitch_control is not None or passing_lanes)) else None

    # 1. Optional Pitch Control (off by default on natural turf)
    if pitch_control is not None:
        turf_layer = out.copy()
        _draw_pitch_control_overlay(turf_layer, geometry, camera_id, pitch_control, step=2, coord_scale=coord_scale)
        blended = cv2.addWeighted(turf_layer, 0.22, out, 0.78, 0.0)
        if gmask is not None:
            out[gmask] = blended[gmask]
        else:
            out = blended

    # 2. Live Passing Lanes on the turf
    if passing_lanes:
        lane_layer = out.copy()
        for lane in passing_lanes:
            ts = np.linspace(0.0, 1.0, 12)
            pts3d = np.column_stack([
                lane.start_xy[0] + ts * (lane.end_xy[0] - lane.start_xy[0]),
                lane.start_xy[1] + ts * (lane.end_xy[1] - lane.start_xy[1]),
                np.zeros_like(ts),
            ])
            uv = _project_3d(geometry, camera_id, pts3d, coord_scale=coord_scale)
            if not np.all(np.isfinite(uv)):
                continue
            pts_i = np.round(uv).astype(np.int32)
            col = (94, 197, 34) if lane.status == "open" else (
                (28, 159, 255) if lane.status == "tight" else (61, 77, 251)
            )
            thick = max(2, int(round(3.0 * scale)))
            cv2.polylines(lane_layer, [pts_i], False, col, thick, cv2.LINE_AA)
            if len(pts_i) >= 2:
                cv2.arrowedLine(
                    lane_layer, tuple(pts_i[-2]), tuple(pts_i[-1]),
                    col, thick, cv2.LINE_AA, tipLength=0.45,
                )
        blended = cv2.addWeighted(lane_layer, 0.72, out, 0.28, 0.0)
        if gmask is not None:
            out[gmask] = blended[gmask]
        else:
            out = blended

    # 3. Completed Pass Kinetic Ground Arcs + Receiver Lock-On Ripples
    if pass_arcs:
        for arc in pass_arcs:
            out = draw_pass_kinetic_arc(
                out, geometry, camera_id,
                arc["start_xy"], arc["end_xy"], arc["distance_m"], arc["team_id"],
                progress=arc["progress"], coord_scale=coord_scale,
            )

    # 4. Perspective 3D Ground Rings under each player's feet + collect Pillow pill badges
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    ring_r = 0.56
    pill_specs: list[tuple[int, int, str, tuple[int, int, int]]] = []
    for p in players_frame:
        px, py = float(p["x"]), float(p["y"])
        team = p.get("team_id", "unknown")
        is_gk = bool(p.get("is_goalkeeper", False))
        col_bgr = GK_ACCENT_BGR if is_gk else TEAM_COLORS_BGR.get(team, TEAM_COLORS_BGR["unknown"])
        col_rgb = (col_bgr[2], col_bgr[1], col_bgr[0])

        ring3d = np.column_stack([px + ring_r * cos_a, py + ring_r * sin_a, np.zeros_like(angles)])
        ring_uv = _project_3d(geometry, camera_id, ring3d, coord_scale=coord_scale)
        if not np.all(np.isfinite(ring_uv)):
            continue
        if np.max(ring_uv[:, 0]) < 0 or np.min(ring_uv[:, 0]) > w or np.max(ring_uv[:, 1]) < 0 or np.min(ring_uv[:, 1]) > h:
            continue
        ring_i = np.round(ring_uv).astype(np.int32)
        cv2.polylines(out, [ring_i], True, (13, 19, 33), max(3, int(round(4.0 * scale))), cv2.LINE_AA)
        cv2.polylines(out, [ring_i], True, col_bgr, max(2, int(round(2.2 * scale))), cv2.LINE_AA)

        anchor_x = int(round(float(np.mean(ring_uv[:, 0]))))
        anchor_y = int(round(float(np.max(ring_uv[:, 1])))) + int(round(6 * scale))
        if 12 < anchor_x < w - 12 and 12 < anchor_y < h - 18:
            label = str(p.get("label", f"P{p.get('player_id', '')}"))
            if is_gk:
                label = f"GK {label}"
            spd_kmh = float(p.get("speed_kmh", 0.0))
            txt = f"{label} {spd_kmh:.0f}k" if spd_kmh >= 14.0 else label
            pill_specs.append((anchor_x, anchor_y, txt, col_rgb))

    # 5. 3D Ball Trail + Anime Fiery Flame Ignition VFX
    uv_air: list[tuple[float, float]] = []
    if ball_trail_xyz and len(ball_trail_xyz) >= 2:
        pts3d = np.asarray(ball_trail_xyz, dtype=float)
        gnd3d = pts3d.copy()
        gnd3d[:, 2] = 0.0
        uv_air_arr = _project_3d(geometry, camera_id, pts3d, coord_scale=coord_scale)
        uv_gnd_arr = _project_3d(geometry, camera_id, gnd3d, coord_scale=coord_scale)
        uv_air = [(float(pt[0]), float(pt[1])) for pt in uv_air_arr]
        n_t = len(pts3d)
        for k in range(n_t - 1):
            if not (np.all(np.isfinite(uv_air_arr[k:k + 2])) and np.all(np.isfinite(uv_gnd_arr[k:k + 2]))):
                continue
            alpha = (k + 1) / n_t
            p0 = tuple(np.round(uv_air_arr[k]).astype(int))
            p1 = tuple(np.round(uv_air_arr[k + 1]).astype(int))
            g0 = tuple(np.round(uv_gnd_arr[k]).astype(int))
            g1 = tuple(np.round(uv_gnd_arr[k + 1]).astype(int))
            cv2.line(out, g0, g1, (30, 36, 46), max(1, int(round(1.8 * scale))), cv2.LINE_AA)
            if flame_intensity <= 0.15:
                is_air = pts3d[k + 1, 2] > 0.25
                tcol = (
                    (int(35 + 55 * alpha), int(155 + 95 * alpha), 255)
                    if is_air
                    else (int(215 * alpha), int(238 * alpha), int(252 * alpha))
                )
                cv2.line(out, p0, p1, tcol, max(2, int(round((1.4 + 2.6 * alpha) * scale))), cv2.LINE_AA)
            if pts3d[k + 1, 2] > 0.25 and k % 3 == 0:
                cv2.line(out, p1, g1, (90, 185, 255), 1, cv2.LINE_AA)

    ball_uv: tuple[float, float] | None = None
    if ball_xyz is not None:
        uv_b = _project_3d(geometry, camera_id, np.array([ball_xyz], dtype=float), coord_scale=coord_scale)[0]
        if np.all(np.isfinite(uv_b)):
            ball_uv = (float(uv_b[0]), float(uv_b[1]))

    # Anime flame & sparks composite (auto-ignites on high-speed shots & goals)
    if flame_system is not None:
        out = flame_system.step_and_draw(out, ball_uv, uv_air, intensity=flame_intensity)

    # Crisp ball core dot
    ball_badge: tuple[int, int, str] | None = None
    if ball_uv is not None:
        bx, by = int(round(ball_uv[0])), int(round(ball_uv[1]))
        if 0 <= bx < w and 0 <= by < h:
            r = max(4, int(round(6.5 * scale)))
            core_col = (180, 245, 255) if flame_intensity > 0.2 else (40, 225, 255)
            cv2.circle(out, (bx, by), r + 2, (13, 19, 33), -1, cv2.LINE_AA)
            cv2.circle(out, (bx, by), r, core_col, -1, cv2.LINE_AA)
            if shot_callout is None and (ball_speed_kmh >= 28.0 or (ball_xyz is not None and ball_xyz[2] >= 0.45)):
                ball_badge = (bx + r + 6, by - r - 12, f"{ball_speed_kmh:.0f} km/h  Z:{ball_xyz[2]:.1f}m")

    # 6. Render all crisp TrueType Pillow player pills + ball telemetry badge in ONE RGBA pass
    if pill_specs or ball_badge is not None:
        pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
        draw = ImageDraw.Draw(pil)
        f_pill = FONTS.get("display", max(11, int(round(14 * scale))))
        for ax, ay, txt, col_rgb in pill_specs:
            bb = draw.textbbox((0, 0), txt, font=f_pill)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            pad_x, pad_y = int(round(5 * scale)), int(round(2 * scale))
            rx1 = max(2, ax - tw // 2 - pad_x)
            ry1 = max(2, ay)
            rx2 = min(w - 2, ax + tw // 2 + pad_x)
            ry2 = min(h - 2, ay + th + 2 * pad_y + 2)
            draw.rounded_rectangle(
                [rx1, ry1, rx2, ry2],
                radius=max(3, int(round(4 * scale))),
                fill=(*HEX_NIGHT_INK, 212),
                outline=(*col_rgb, 240),
                width=1,
            )
            draw.text((rx1 + pad_x, ry1 + pad_y - 1), txt, font=f_pill, fill=(*HEX_TEXT_MAIN, 250))

        if ball_badge is not None:
            bx, by, btxt = ball_badge
            f_bm = FONTS.get("mono", max(10, int(round(12 * scale))))
            bb = draw.textbbox((0, 0), btxt, font=f_bm)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            bx = max(8, min(w - tw - 16, bx))
            by = max(8, min(h - th - 12, by))
            b_edge = HEX_IGNITION_AMBER if flame_intensity > 0.2 else HEX_ELECTRIC_SKY
            draw.rounded_rectangle(
                [bx - 6, by - 3, bx + tw + 6, by + th + 4],
                radius=5,
                fill=(*HEX_NIGHT_INK, 220),
                outline=(*b_edge, 245),
                width=1,
            )
            draw.text((bx, by - 1), btxt, font=f_bm, fill=(*(HEX_IGNITION_CORE if flame_intensity > 0.2 else HEX_TEXT_MAIN), 255))

        out = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    # 7. Optional 3D Calibrated Goal-Plane CV Flash (on goal crossing)
    if goal_flash is not None and pitch is not None:
        gplane = pitch.right_goal if goal_flash.get("goal_side") == "right" else pitch.left_goal
        out = draw_goal_plane_cv_flash(
            out, geometry, camera_id, gplane,
            goal_flash["hit_xyz"], goal_flash.get("speed_kmh", 0.0),
            progress=goal_flash["progress"], coord_scale=coord_scale,
        )

    # 7b. Optional Optical-Radar Shot Telemetry Callout (non-goal shots in flight)
    if shot_callout is not None and goal_flash is None and ball_uv is not None:
        out = draw_shot_telemetry_callout(
            out,
            ball_uv,
            speed_kmh=float(shot_callout.get("speed_kmh", ball_speed_kmh)),
            shooter_label=str(shot_callout.get("callout_label") or shot_callout.get("shooter_label", "")),
            team_id=str(shot_callout.get("team_id", "team_a")),
            distance_m=float(shot_callout.get("distance_m", 0.0)),
            outcome=str(shot_callout.get("outcome", "off_target")),
            progress=float(shot_callout.get("progress", 0.35)),
            scale=scale,
        )

    # 8. Optional VAR / SAOT Offside calibrated lines
    if offside_check is not None and pitch is not None:
        out = draw_var_offside_overlay(out, geometry, camera_id, offside_check, pitch, coord_scale=coord_scale)

    return out


def draw_var_offside_overlay(
    frame_bgr: np.ndarray,
    geometry,
    camera_id: str,
    check: OffsideCheck,
    pitch: PitchGeometry,
    *,
    coord_scale: float = 1.0,
) -> np.ndarray:
    """Project lens-distortion-aware Blue (defender) and Red/Green (attacker) VAR offside lines + Pillow banner."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.55, w / 1920.0)
    ys = np.linspace(pitch.y_bounds[0], pitch.y_bounds[1], 40)

    def _draw_x_line(x_val: float, color_bgr: tuple[int, int, int], thickness: int) -> None:
        pts3d = np.column_stack([np.full_like(ys, x_val), ys, np.zeros_like(ys)])
        uv = _project_3d(geometry, camera_id, pts3d, coord_scale=coord_scale)
        valid = np.all(np.isfinite(uv), axis=1)
        if int(valid.sum()) >= 2:
            pts_i = np.round(uv[valid]).astype(np.int32)
            cv2.polylines(out, [pts_i], False, (13, 19, 33), thickness + 2, cv2.LINE_AA)
            cv2.polylines(out, [pts_i], False, color_bgr, thickness, cv2.LINE_AA)

    thick = max(2, int(round(3.0 * scale)))
    _draw_x_line(check.offside_line_x, TEAM_COLORS_BGR["team_a"], thick)
    att_rgb = HEX_SIGNAL_RED if check.is_offside else HEX_GREEN_OK
    _draw_x_line(check.receiver_x, (att_rgb[2], att_rgb[1], att_rgb[0]), thick)

    verdict = "OFFSIDE" if check.is_offside else "ONSIDE"
    sign = "+" if check.margin_m >= 0 else ""
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(pil)
    f_disp = FONTS.get("display", max(16, int(round(22 * scale))))
    f_mono = FONTS.get("mono", max(11, int(round(14 * scale))))
    txt_l = f"VAR SAOT  {verdict}"
    txt_r = f"  {sign}{check.margin_m:.2f}m"
    b1 = draw.textbbox((0, 0), txt_l, font=f_disp)
    b2 = draw.textbbox((0, 0), txt_r, font=f_mono)
    tot_w = (b1[2] - b1[0]) + (b2[2] - b2[0]) + 28
    bh = max(b1[3] - b1[1], b2[3] - b2[1]) + 14
    x1 = max(12, (w - tot_w) // 2)
    y1 = int(round(12 * scale))
    draw.rounded_rectangle(
        [x1, y1, x1 + tot_w, y1 + bh],
        radius=7,
        fill=(*HEX_NIGHT_INK, 232),
        outline=(*att_rgb, 255),
        width=2,
    )
    draw.text((x1 + 14, y1 + 5), txt_l, font=f_disp, fill=(*att_rgb, 255))
    draw.text((x1 + 14 + (b1[2] - b1[0]), y1 + 8), txt_r, font=f_mono, fill=(*HEX_TEXT_MAIN, 255))
    return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


_3D_PITCH_CACHE: dict[tuple, tuple[np.ndarray, dict[str, Any]]] = {}


def _build_3d_camera_basis(
    pitch: PitchGeometry,
    size: tuple[int, int],
    *,
    elev_deg: float = 31.0,
    azim_deg: float = -56.0,
) -> dict[str, Any]:
    """Compute a clean calibrated 3D isometric-perspective projection filling the 960x540 panel."""
    W, H = size
    x0, x1 = pitch.x_bounds
    y0, y1 = pitch.y_bounds
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.4

    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    cam_dir = np.array([
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        math.sin(el),
    ], dtype=float)
    fwd = -cam_dir
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(fwd, world_up)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, fwd)
    up /= max(float(np.linalg.norm(up)), 1e-9)

    cam_dist = 145.0

    def _raw_proj(pts_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = pts_xyz - np.array([cx, cy, cz], dtype=float)
        u = rel @ right
        v = rel @ up
        depth = rel @ fwd
        persp = cam_dist / np.maximum(cam_dist + depth, 20.0)
        return np.column_stack([u * persp, -v * persp]), depth

    corners = np.array([
        [x0 - 1.2, y0 - 0.5, 0.0],
        [x1 + 1.2, y0 - 0.5, 0.0],
        [x1 + 1.2, y1 + 0.5, 0.0],
        [x0 - 1.2, y1 + 0.5, 0.0],
        [x0 - 1.2, y1 + 0.5, 4.4],
        [x1 + 1.2, y1 + 0.5, 4.4],
        [x0 - 1.2, y0 - 0.5, 3.0],
    ], dtype=float)
    uv_c, _ = _raw_proj(corners)
    min_u, max_u = float(uv_c[:, 0].min()), float(uv_c[:, 0].max())
    min_v, max_v = float(uv_c[:, 1].min()), float(uv_c[:, 1].max())
    span_u = max(max_u - min_u, 1e-3)
    span_v = max(max_v - min_v, 1e-3)

    pad_l, pad_r, pad_t, pad_b = 26.0, 26.0, 18.0, 48.0
    scale = min((W - pad_l - pad_r) / span_u, (H - pad_t - pad_b) / span_v)
    ox = pad_l + 0.5 * (W - pad_l - pad_r - span_u * scale) - min_u * scale
    oy = pad_t + 0.5 * (H - pad_t - pad_b - span_v * scale) - min_v * scale

    return {
        "center": np.array([cx, cy, cz], dtype=float),
        "right": right,
        "up": up,
        "fwd": fwd,
        "cam_dist": cam_dist,
        "scale": scale,
        "ox": ox,
        "oy": oy,
    }


def _proj3(basis: dict[str, Any], x: float, y: float, z: float = 0.0) -> tuple[int, int, float]:
    rel = np.array([x, y, z], dtype=float) - basis["center"]
    u = float(np.dot(rel, basis["right"]))
    v = float(np.dot(rel, basis["up"]))
    depth = float(np.dot(rel, basis["fwd"]))
    persp = basis["cam_dist"] / max(basis["cam_dist"] + depth, 20.0)
    px = int(round(basis["ox"] + u * persp * basis["scale"]))
    py = int(round(basis["oy"] - v * persp * basis["scale"]))
    return px, py, depth


def _get_3d_pitch_background(pitch: PitchGeometry, size: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Build and cache the static 3D stadium pitch background (turf stripes, lines, walls, 3D goals)."""
    key = (pitch.x_bounds, pitch.y_bounds, pitch.halfway_x, pitch.penalty_y_bounds, size)
    if key in _3D_PITCH_CACHE:
        return _3D_PITCH_CACHE[key]

    W, H = size
    basis = _build_3d_camera_basis(pitch, size)
    canvas = np.full((H, W, 3), (HEX_NIGHT_INK[2], HEX_NIGHT_INK[1], HEX_NIGHT_INK[0]), dtype=np.uint8)
    x0, x1 = pitch.x_bounds
    y0, y1 = pitch.y_bounds

    def _p2(x: float, y: float, z: float = 0.0) -> tuple[int, int]:
        px, py, _ = _proj3(basis, x, y, z)
        return px, py

    def _poly(pts3d: list[tuple[float, float, float]]) -> np.ndarray:
        return np.array([_p2(*pt) for pt in pts3d], dtype=np.int32)

    # 1. Subtle 3D back/left boundary walls (z=0..4.2m) for authentic stadium depth
    wall_h = 4.2
    wall_ov = canvas.copy()
    back_wall = _poly([(x0, y1, 0.0), (x1, y1, 0.0), (x1, y1, wall_h), (x0, y1, wall_h)])
    left_wall = _poly([(x0, y0, 0.0), (x0, y1, 0.0), (x0, y1, wall_h), (x0, y0, wall_h)])
    cv2.fillPoly(wall_ov, [back_wall], (46, 34, 62))
    cv2.fillPoly(wall_ov, [left_wall], (40, 30, 54))
    canvas = cv2.addWeighted(wall_ov, 0.45, canvas, 0.55, 0.0)

    grid_col = (74, 58, 92)
    for k in range(1, 14):
        gx = x0 + (x1 - x0) * (k / 14.0)
        cv2.line(canvas, _p2(gx, y1, 0.0), _p2(gx, y1, wall_h), grid_col, 1, cv2.LINE_AA)
    for k in range(1, 8):
        gy = y0 + (y1 - y0) * (k / 8.0)
        cv2.line(canvas, _p2(x0, gy, 0.0), _p2(x0, gy, wall_h), grid_col, 1, cv2.LINE_AA)
    for gz in (1.4, 2.8, wall_h):
        cv2.line(canvas, _p2(x0, y1, gz), _p2(x1, y1, gz), grid_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(x0, y0, gz), _p2(x0, y1, gz), grid_col, 1, cv2.LINE_AA)

    # 2. 3D turf surface with subtle alternating mowed stripes
    cv2.fillPoly(canvas, [_poly([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])], (34, 64, 38))
    for i in range(10):
        if i % 2 == 0:
            xa = x0 + (x1 - x0) * (i / 10.0)
            xb = x0 + (x1 - x0) * ((i + 1) / 10.0)
            cv2.fillPoly(canvas, [_poly([(xa, y0, 0.0), (xb, y0, 0.0), (xb, y1, 0.0), (xa, y1, 0.0)])], (40, 74, 44))

    # 3. Crisp white 3D pitch markings
    line_col = (205, 224, 212)
    cv2.polylines(canvas, [_poly([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)])], True, line_col, 2, cv2.LINE_AA)
    cv2.line(canvas, _p2(pitch.halfway_x, y0), _p2(pitch.halfway_x, y1), line_col, 2, cv2.LINE_AA)

    angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    cy_mid = 0.5 * (y0 + y1)
    circle_pts = [_p2(pitch.halfway_x + 3.5 * math.cos(a), cy_mid + 3.5 * math.sin(a), 0.0) for a in angs]
    cv2.polylines(canvas, [np.array(circle_pts, dtype=np.int32)], True, line_col, 1, cv2.LINE_AA)

    py_lo, py_hi = pitch.penalty_y_bounds
    cv2.polylines(canvas, [_poly([
        (x0, py_lo, 0.0), (pitch.left_penalty_x_max, py_lo, 0.0),
        (pitch.left_penalty_x_max, py_hi, 0.0), (x0, py_hi, 0.0),
    ])], False, line_col, 2, cv2.LINE_AA)
    cv2.polylines(canvas, [_poly([
        (x1, py_lo, 0.0), (pitch.right_penalty_x_min, py_lo, 0.0),
        (pitch.right_penalty_x_min, py_hi, 0.0), (x1, py_hi, 0.0),
    ])], False, line_col, 2, cv2.LINE_AA)

    # 4. True 3D Goals (posts, crossbar, back frame & net ribs)
    for g in (pitch.left_goal, pitch.right_goal):
        gx = g.x_mean
        gx_out = gx + 1.25 * g.outward_x_sign
        gz = float(g.z_max)
        net_col = (145, 165, 158)
        post_col = (240, 245, 250)
        for frac in (0.25, 0.50, 0.75):
            gy = g.y_min + (g.y_max - g.y_min) * frac
            cv2.line(canvas, _p2(gx, gy, gz), _p2(gx_out, gy, gz), net_col, 1, cv2.LINE_AA)
            cv2.line(canvas, _p2(gx_out, gy, 0.0), _p2(gx_out, gy, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_min, 0.0), _p2(gx_out, g.y_min, 0.0), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_max, 0.0), _p2(gx_out, g.y_max, 0.0), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx_out, g.y_min, 0.0), _p2(gx_out, g.y_max, 0.0), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx_out, g.y_min, 0.0), _p2(gx_out, g.y_min, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx_out, g.y_max, 0.0), _p2(gx_out, g.y_max, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx_out, g.y_min, gz), _p2(gx_out, g.y_max, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_min, gz), _p2(gx_out, g.y_min, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_max, gz), _p2(gx_out, g.y_max, gz), net_col, 1, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_min, 0.0), _p2(gx, g.y_min, gz), post_col, 2, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_max, 0.0), _p2(gx, g.y_max, gz), post_col, 2, cv2.LINE_AA)
        cv2.line(canvas, _p2(gx, g.y_min, gz), _p2(gx, g.y_max, gz), post_col, 2, cv2.LINE_AA)

    _3D_PITCH_CACHE[key] = (canvas, basis)
    return canvas, basis


def _draw_2d_minimap_inset(
    canvas: np.ndarray,
    pitch: PitchGeometry,
    players_frame: list[dict],
    ball_xyz: tuple[float, float, float] | None,
    *,
    inset_size: tuple[int, int] = (240, 135),
    margin: int = 10,
) -> None:
    """Draw a crisp 1/16-area (240x135) 2D top-down tactical minimap in the bottom-right corner."""
    H, W = canvas.shape[:2]
    mw, mh = inset_size
    x_off = W - mw - margin
    y_off = H - mh - margin
    if x_off < 0 or y_off < 0:
        return

    mini = np.full((mh, mw, 3), (HEX_NIGHT_INK[2], HEX_NIGHT_INK[1], HEX_NIGHT_INK[0]), dtype=np.uint8)
    pad_x, pad_y = 10, 10
    x0, x1 = pitch.x_bounds
    y0, y1 = pitch.y_bounds
    s = min((mw - 2 * pad_x) / max(x1 - x0, 1e-3), (mh - 2 * pad_y) / max(y1 - y0, 1e-3))
    ox = (mw - (x1 - x0) * s) * 0.5
    oy = (mh - (y1 - y0) * s) * 0.5

    def _mpx(x: float, y: float) -> tuple[int, int]:
        return int(round(ox + (x - x0) * s)), int(round(oy + (y1 - y) * s))

    tl, br = _mpx(x0, y1), _mpx(x1, y0)
    cv2.rectangle(mini, tl, br, (32, 60, 36), -1)
    lcol = (170, 195, 178)
    cv2.rectangle(mini, tl, br, lcol, 1, cv2.LINE_AA)
    cv2.line(mini, _mpx(pitch.halfway_x, y0), _mpx(pitch.halfway_x, y1), lcol, 1, cv2.LINE_AA)
    cv2.circle(mini, _mpx(pitch.halfway_x, 0.5 * (y0 + y1)), max(4, int(round(3.5 * s))), lcol, 1, cv2.LINE_AA)
    py_lo, py_hi = pitch.penalty_y_bounds
    cv2.rectangle(mini, _mpx(x0, py_hi), _mpx(pitch.left_penalty_x_max, py_lo), lcol, 1, cv2.LINE_AA)
    cv2.rectangle(mini, _mpx(pitch.right_penalty_x_min, py_hi), _mpx(x1, py_lo), lcol, 1, cv2.LINE_AA)

    for p in players_frame:
        pt = _mpx(float(p["x"]), float(p["y"]))
        team = p.get("team_id", "unknown")
        is_gk = bool(p.get("is_goalkeeper", False))
        col = TEAM_COLORS_BGR.get(team, TEAM_COLORS_BGR["unknown"])
        edge = GK_ACCENT_BGR if is_gk else (13, 19, 33)
        cv2.circle(mini, pt, 5, edge, -1, cv2.LINE_AA)
        cv2.circle(mini, pt, 3, col, -1, cv2.LINE_AA)

    if ball_xyz is not None:
        bpt = _mpx(float(ball_xyz[0]), float(ball_xyz[1]))
        cv2.circle(mini, bpt, 4, (13, 19, 33), -1, cv2.LINE_AA)
        cv2.circle(mini, bpt, 3, (120, 245, 255), -1, cv2.LINE_AA)

    roi = canvas[y_off:y_off + mh, x_off:x_off + mw]
    canvas[y_off:y_off + mh, x_off:x_off + mw] = cv2.addWeighted(mini, 0.90, roi, 0.10, 0.0)
    border_bgr = (HEX_HAIRLINE[2], HEX_HAIRLINE[1], HEX_HAIRLINE[0])
    cv2.rectangle(canvas, (x_off, y_off), (x_off + mw - 1, y_off + mh - 1), border_bgr, 1, cv2.LINE_AA)


def draw_tactical_3d_panel(
    pitch: PitchGeometry,
    players_frame: list[dict],
    *,
    ball_xyz: tuple[float, float, float] | None = None,
    ball_trail_xyz: list[tuple[float, float, float]] | None = None,
    recent_pass_segments: list[tuple[tuple[float, float], tuple[float, float], str]] | None = None,
    background_bgr: np.ndarray | None = None,
    size: tuple[int, int] = (960, 540),
    flame_intensity: float = 0.0,
) -> np.ndarray:
    """Render the bottom-left 960x540 true 3D Tactical View with a 1/16-area 2D minimap inset."""
    W, H = size
    bg, basis = _get_3d_pitch_background(pitch, size)
    canvas = bg.copy()

    def _p2(x: float, y: float, z: float = 0.0) -> tuple[int, int]:
        px, py, _ = _proj3(basis, x, y, z)
        return px, py

    # 1. Recent pass comet arcs projected directly onto the 3D turf
    if recent_pass_segments:
        n_p = len(recent_pass_segments)
        for idx_p, (p_start, p_end, team_id) in enumerate(recent_pass_segments[-4:]):
            fade = 0.35 + 0.65 * ((idx_p + 1) / max(n_p, 1))
            base = TEAM_COLORS_BGR.get(team_id, (200, 200, 200))
            ts = np.linspace(0.0, 1.0, 10)
            for k in range(len(ts) - 1):
                a = fade * ((k + 1) / len(ts))
                q0 = _p2(p_start[0] + ts[k] * (p_end[0] - p_start[0]), p_start[1] + ts[k] * (p_end[1] - p_start[1]), 0.03)
                q1 = _p2(p_start[0] + ts[k + 1] * (p_end[0] - p_start[0]), p_start[1] + ts[k + 1] * (p_end[1] - p_start[1]), 0.03)
                col = (int(base[0] * a), int(base[1] * a), int(base[2] * a))
                cv2.line(canvas, q0, q1, col, max(1, int(round(1 + 2.2 * a))), cv2.LINE_AA)

    # 2. 3D Ball Trail (true Z altitude trajectory + optional shot/goal flame glow)
    if ball_trail_xyz and len(ball_trail_xyz) >= 2:
        glow = np.zeros_like(canvas) if flame_intensity > 0.2 else None
        for k in range(len(ball_trail_xyz) - 1):
            a = (k + 1) / len(ball_trail_xyz)
            p0 = _p2(ball_trail_xyz[k][0], ball_trail_xyz[k][1], max(0.0, float(ball_trail_xyz[k][2])))
            p1 = _p2(ball_trail_xyz[k + 1][0], ball_trail_xyz[k + 1][1], max(0.0, float(ball_trail_xyz[k + 1][2])))
            if glow is not None:
                cv2.line(glow, p0, p1, (int(30 * a), int(145 * a), int(255 * a)), max(3, int(3 + 6 * a)), cv2.LINE_AA)
                cv2.line(glow, p0, p1, (int(175 * a), int(242 * a), int(255 * a)), max(1, int(1 + 2.5 * a)), cv2.LINE_AA)
            else:
                col = (int(60 * a), int(185 + 65 * a), 255) if ball_trail_xyz[k + 1][2] > 0.25 else (int(210 * a), int(238 * a), int(252 * a))
                cv2.line(canvas, p0, p1, col, max(1, int(1 + 2.5 * a)), cv2.LINE_AA)
        if glow is not None:
            canvas = cv2.add(canvas, cv2.add(glow, cv2.GaussianBlur(glow, (9, 9), 0)))

    # 3. 3D Players sorted back-to-front by camera depth (painter's algorithm)
    player_draw_list = []
    for p in players_frame:
        px_m, py_m = float(p["x"]), float(p["y"])
        bx, by, depth = _proj3(basis, px_m, py_m, 0.0)
        hx, hy, _ = _proj3(basis, px_m, py_m, 1.45)
        player_draw_list.append((depth, bx, by, hx, hy, p))
    player_draw_list.sort(key=lambda item: item[0], reverse=True)

    for _depth, bx, by, hx, hy, p in player_draw_list:
        team = p.get("team_id", "unknown")
        is_gk = bool(p.get("is_goalkeeper", False))
        col_bgr = GK_ACCENT_BGR if is_gk else TEAM_COLORS_BGR.get(team, TEAM_COLORS_BGR["unknown"])
        cv2.ellipse(canvas, (bx, by), (9, 5), 0, 0, 360, (13, 19, 33), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (bx, by), (8, 4), 0, 0, 360, col_bgr, 1, cv2.LINE_AA)
        cv2.line(canvas, (bx, by), (hx, hy), col_bgr, 2, cv2.LINE_AA)

    b_top = None
    if ball_xyz is not None:
        bx_m, by_m, bz_m = float(ball_xyz[0]), float(ball_xyz[1]), max(0.0, float(ball_xyz[2]))
        gx, gy, _ = _proj3(basis, bx_m, by_m, 0.0)
        tx, ty, _ = _proj3(basis, bx_m, by_m, bz_m)
        b_top = (tx, ty, bz_m)
        if bz_m > 0.12:
            cv2.ellipse(canvas, (gx, gy), (6, 3), 0, 0, 360, (13, 19, 33), -1, cv2.LINE_AA)
            cv2.line(canvas, (gx, gy), (tx, ty), (245, 215, 70), 1, cv2.LINE_AA)

    # 4. Crisp Pillow player head badges, 3D ball sphere, and title
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(pil)
    f_hdr = FONTS.get("sans_bold", 15)
    f_num = FONTS.get("display", 14)
    draw.text((22, 14), "3D tactical view", font=f_hdr, fill=(*HEX_TEXT_MUTED, 255))

    for _depth, _bx, _by, hx, hy, p in player_draw_list:
        team = p.get("team_id", "unknown")
        is_gk = bool(p.get("is_goalkeeper", False))
        bgr = TEAM_COLORS_BGR.get(team, TEAM_COLORS_BGR["unknown"])
        rgb = (bgr[2], bgr[1], bgr[0])
        r = 11
        ring_rgb = HEX_IGNITION_AMBER if is_gk else HEX_NIGHT_INK
        draw.ellipse([hx - r - 2, hy - r - 2, hx + r + 2, hy + r + 2], fill=(*ring_rgb, 255))
        draw.ellipse([hx - r, hy - r, hx + r, hy + r], fill=(*rgb, 255))
        lbl = str(p.get("jersey_number") or p.get("label", "")).replace("#", "")[:3]
        bb = draw.textbbox((0, 0), lbl, font=f_num)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((hx - tw // 2, hy - th // 2 - 2), lbl, font=f_num, fill=(*HEX_NIGHT_INK, 255))

    if b_top is not None:
        tx, ty, bz_m = b_top
        br_px = int(round(6 + min(bz_m, 3.0) * 1.4))
        if flame_intensity > 0.2:
            draw.ellipse([tx - br_px - 6, ty - br_px - 6, tx + br_px + 6, ty + br_px + 6], fill=(*HEX_IGNITION_AMBER, 130))
        draw.ellipse([tx - br_px - 2, ty - br_px - 2, tx + br_px + 2, ty + br_px + 2], fill=(*HEX_NIGHT_INK, 255))
        draw.ellipse([tx - br_px, ty - br_px, tx + br_px, ty + br_px], fill=(*(HEX_IGNITION_CORE if flame_intensity > 0.2 else (255, 224, 102)), 255))

    out = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

    # 5. Compact 2D top-down tactical minimap in bottom-right corner (exact 1/16 area: W/4 x H/4)
    _draw_2d_minimap_inset(out, pitch, players_frame, ball_xyz, inset_size=(W // 4, H // 4), margin=10)
    return out


def _high_striker_segment_color(idx: int, total: int) -> tuple[int, int, int]:
    """Arcade High-Striker LED ramp: cool cyan -> green -> amber -> crimson -> white-gold."""
    frac = idx / max(total - 1, 1)
    if frac < 0.30:
        return HEX_ELECTRIC_SKY
    if frac < 0.55:
        return HEX_GREEN_OK
    if frac < 0.78:
        return HEX_IGNITION_AMBER
    if frac < 0.92:
        return HEX_SIGNAL_RED
    return HEX_IGNITION_CORE


def render_stats_panel(
    frame_stat: dict[str, Any],
    *,
    team_a_name: str = "Blue",
    team_b_name: str = "Red",
    size: tuple[int, int] = (960, 540),
    anim_state: BoardAnimationState | None = None,
) -> np.ndarray:
    """Render the studio-grade Pillow TTF Live Match Stats Board with reactive bars, High-Striker gauge & GOOOL! sweep."""
    W, H = size
    pil = Image.new("RGBA", (W, H), (*HEX_NIGHT_INK, 255))
    draw = ImageDraw.Draw(pil)

    col_a = HEX_ELECTRIC_SKY
    col_b = HEX_SIGNAL_RED
    bar_bg = (30, 42, 64, 255)
    t_a_disp = team_a_name.title()
    t_b_disp = team_b_name.title()

    # ---- 1. Top Broadcast Scorebar ----
    draw.rectangle([0, 0, W, 86], fill=(*HEX_FLOODLIGHT, 255))
    draw.line([(0, 86), (W, 86)], fill=(*HEX_HAIRLINE, 255), width=2)

    ts = float(frame_stat.get("timestamp_s", 0.0))
    mm, ss = int(ts // 60), int(ts % 60)
    frac = int(round((ts - int(ts)) * 100)) % 100
    fidx_lbl = frame_stat.get("frame_idx")
    score = frame_stat.get("score", {"team_a": 0, "team_b": 0})
    poss_team = frame_stat.get("possession_team")

    f_team = FONTS.get("display", 34)
    f_score = FONTS.get("display", 46)
    f_mono_clk = FONTS.get("mono", 14)

    # Team A side bar + name + pulsing possession dot
    draw.rounded_rectangle([24, 18, 34, 68], radius=3, fill=(*col_a, 255))
    draw.text((48, 22), t_a_disp, font=f_team, fill=(*HEX_TEXT_MAIN, 255))
    if poss_team == "team_a":
        pulse = 0.55 + 0.45 * math.sin((anim_state.clock_phase if anim_state else 0.0) * 6.0)
        draw.ellipse([176, 34, 190, 48], fill=(*col_a, int(255 * pulse)))

    # Team B side bar + name + pulsing possession dot
    draw.rounded_rectangle([W - 34, 18, W - 24, 68], radius=3, fill=(*col_b, 255))
    bb_b = draw.textbbox((0, 0), t_b_disp, font=f_team)
    draw.text((W - 48 - (bb_b[2] - bb_b[0]), 22), t_b_disp, font=f_team, fill=(*HEX_TEXT_MAIN, 255))
    if poss_team == "team_b":
        pulse = 0.55 + 0.45 * math.sin((anim_state.clock_phase if anim_state else 0.0) * 6.0)
        draw.ellipse([W - 190, 34, W - 176, 48], fill=(*col_b, int(255 * pulse)))

    # Center Score with pulse-on-goal
    sa = int(score.get("team_a", 0))
    sb = int(score.get("team_b", 0))
    pa_t = anim_state.score_pulse_t.get("team_a", 0.0) if anim_state else 0.0
    pb_t = anim_state.score_pulse_t.get("team_b", 0.0) if anim_state else 0.0
    score_col_a = HEX_IGNITION_CORE if pa_t > 0.05 else HEX_TEXT_MAIN
    score_col_b = HEX_IGNITION_CORE if pb_t > 0.05 else HEX_TEXT_MAIN
    cx = W // 2
    draw.text((cx - 46, 6), str(sa), font=FONTS.get("display", 52 if pa_t > 0.05 else 46), fill=(*score_col_a, 255))
    draw.text((cx - 8, 8), "–", font=f_score, fill=(*HEX_TEXT_MUTED, 255))
    draw.text((cx + 26, 6), str(sb), font=FONTS.get("display", 52 if pb_t > 0.05 else 46), fill=(*score_col_b, 255))

    clk_txt = (
        f"{mm:02d}:{ss:02d}.{frac:02d}  F:{int(fidx_lbl):04d}"
        if fidx_lbl is not None
        else f"{mm:02d}:{ss:02d}.{frac:02d}"
    )
    bb_c = draw.textbbox((0, 0), clk_txt, font=f_mono_clk)
    draw.text((cx - (bb_c[2] - bb_c[0]) // 2, 62), clk_txt, font=f_mono_clk, fill=(*HEX_GREEN_OK, 255))

    # ---- 2. Spring-Eased Mirrored Stat Bars with Reactive Shimmer & +1 Pass Delta ----
    poss = frame_stat.get("possession_pct", {"team_a": 50.0, "team_b": 50.0})
    p_ok = frame_stat.get("passes_completed", {"team_a": 0, "team_b": 0})
    p_acc = frame_stat.get("pass_accuracy_pct", {"team_a": 0.0, "team_b": 0.0})
    sh = frame_stat.get("shots", {"team_a": 0, "team_b": 0})
    sh_on = frame_stat.get("shots_on_target", {"team_a": 0, "team_b": 0})
    to = frame_stat.get("turnovers", {"team_a": 0, "team_b": 0})
    ic = frame_stat.get("interceptions", {"team_a": 0, "team_b": 0})
    off = frame_stat.get("offsides", {"team_a": 0, "team_b": 0})
    tdist = frame_stat.get("team_distance_m", {"team_a": 0.0, "team_b": 0.0})
    tspr = frame_stat.get("team_sprints", {"team_a": 0, "team_b": 0})
    tshot = frame_stat.get("top_shot_kmh", {"team_a": {"speed_kmh": 0.0, "label": "-"}, "team_b": {"speed_kmh": 0.0, "label": "-"}})

    rows = [
        ("poss", "Possession", f"{poss['team_a']:.0f}%", f"{poss['team_b']:.0f}%", float(poss["team_a"]), float(poss["team_b"])),
        ("pass", "Pass accuracy", f"{p_ok['team_a']} ({p_acc['team_a']:.0f}%)", f"{p_ok['team_b']} ({p_acc['team_b']:.0f}%)", float(p_ok["team_a"]), float(p_ok["team_b"])),
        ("shot", "Shots on target", f"{sh['team_a']} ({sh_on['team_a']})", f"{sh['team_b']} ({sh_on['team_b']})", float(sh["team_a"]), float(sh["team_b"])),
        ("inter", "Interceptions / Lost", f"{ic['team_a']} / {to['team_a']}", f"{ic['team_b']} / {to['team_b']}", float(ic["team_a"]), float(ic["team_b"])),
        ("off", "VAR offside alerts", f"{off['team_a']}", f"{off['team_b']}", float(off["team_a"]), float(off["team_b"])),
        ("dist", "Distance & sprints", f"{tdist['team_a'] / 1000.0:.2f} km ({tspr['team_a']})", f"{tdist['team_b'] / 1000.0:.2f} km ({tspr['team_b']})", float(tdist["team_a"]), float(tdist["team_b"])),
    ]

    f_val = FONTS.get("display", 22)
    f_lbl = FONTS.get("sans", 14)
    f_delta = FONTS.get("display", 18)

    bar_left, bar_right = 40, W - 40
    bar_mid = W // 2
    half_w = (bar_right - bar_left) // 2 - 5
    y = 98
    row_h = 46

    for rkey, title, val_a, val_b, num_a, num_b in rows:
        shim_a = anim_state.shimmer_t.get(f"{rkey}_team_a", 0.0) if anim_state else 0.0
        shim_b = anim_state.shimmer_t.get(f"{rkey}_team_b", 0.0) if anim_state else 0.0
        del_a = anim_state.delta_t.get(f"{rkey}_team_a", 0.0) if anim_state else 0.0
        del_b = anim_state.delta_t.get(f"{rkey}_team_b", 0.0) if anim_state else 0.0

        # Values + Center Sentence-Case Label
        va_col = HEX_IGNITION_CORE if shim_a > 0.1 else HEX_TEXT_MAIN
        vb_col = HEX_IGNITION_CORE if shim_b > 0.1 else HEX_TEXT_MAIN
        draw.text((bar_left, y - 2), val_a, font=f_val, fill=(*va_col, 255))
        bb_t = draw.textbbox((0, 0), title, font=f_lbl)
        draw.text((cx - (bb_t[2] - bb_t[0]) // 2, y + 3), title, font=f_lbl, fill=(*HEX_TEXT_MUTED, 255))
        bb_r = draw.textbbox((0, 0), val_b, font=f_val)
        draw.text((bar_right - (bb_r[2] - bb_r[0]), y - 2), val_b, font=f_val, fill=(*vb_col, 255))

        # Floating +1 pass delta tick
        if del_a > 0.02:
            p = 1.0 - del_a / 0.75
            dy = int(round(12 * ease_out_cubic(p)))
            bb_la = draw.textbbox((0, 0), val_a, font=f_val)
            draw.text((bar_left + (bb_la[2] - bb_la[0]) + 8, y - 2 - dy), "+1", font=f_delta, fill=(*col_a, int(255 * (1.0 - p))))
        if del_b > 0.02:
            p = 1.0 - del_b / 0.75
            dy = int(round(12 * ease_out_cubic(p)))
            draw.text((bar_right - (bb_r[2] - bb_r[0]) - 26, y - 2 - dy), "+1", font=f_delta, fill=(*col_b, int(255 * (1.0 - p))))

        # Smooth spring-eased mirrored bars
        tot = num_a + num_b
        tgt_a = (num_a / tot) if tot > 1e-6 else 0.0
        tgt_b = (num_b / tot) if tot > 1e-6 else 0.0
        fa = anim_state.ease_value(f"{rkey}_a", tgt_a) if anim_state else tgt_a
        fb = anim_state.ease_value(f"{rkey}_b", tgt_b) if anim_state else tgt_b

        by1, by2 = y + 24, y + 33
        draw.rounded_rectangle([bar_left, by1, bar_mid - 4, by2], radius=4, fill=bar_bg)
        draw.rounded_rectangle([bar_mid + 4, by1, bar_right, by2], radius=4, fill=bar_bg)

        wa = int(round(half_w * max(0.0, min(1.0, fa))))
        wb = int(round(half_w * max(0.0, min(1.0, fb))))
        if wa > 3:
            ax1, ax2 = bar_mid - 4 - wa, bar_mid - 4
            draw.rounded_rectangle([ax1, by1, ax2, by2], radius=4, fill=(*col_a, 255))
            if shim_a > 0.02:
                sp = max(0.0, min(1.0, 1.0 - shim_a / 0.90))
                sx = int(ax2 - sp * wa)
                rx1, rx2 = max(ax1, sx - 22), min(ax2, sx + 22)
                if rx2 > rx1 + 1:
                    draw.rounded_rectangle([rx1, by1, rx2, by2], radius=4, fill=(235, 250, 255, int(220 * (1.0 - sp))))
            elif rkey == "poss" and poss_team == "team_a":
                draw.rounded_rectangle([ax1, by1, min(ax2, ax1 + 10), by2], radius=4, fill=(220, 245, 255, 190))

        if wb > 3:
            bx1, bx2 = bar_mid + 4, bar_mid + 4 + wb
            draw.rounded_rectangle([bx1, by1, bx2, by2], radius=4, fill=(*col_b, 255))
            if shim_b > 0.02:
                sp = max(0.0, min(1.0, 1.0 - shim_b / 0.90))
                sx = int(bx1 + sp * wb)
                rx1, rx2 = max(bx1, sx - 22), min(bx2, sx + 22)
                if rx2 > rx1 + 1:
                    draw.rounded_rectangle([rx1, by1, rx2, by2], radius=4, fill=(255, 235, 225, int(220 * (1.0 - sp))))
            elif rkey == "poss" and poss_team == "team_b":
                draw.rounded_rectangle([max(bx1, bx2 - 10), by1, bx2, by2], radius=4, fill=(255, 220, 210, 190))

        y += row_h

    # ---- 3. Arcade High-Striker Shot Power Gauge (0 -> 100 km/h segmented LED bar!) ----
    spd_a = float(tshot["team_a"]["speed_kmh"])
    lbl_a = str(tshot["team_a"]["label"])
    spd_b = float(tshot["team_b"]["speed_kmh"])
    lbl_b = str(tshot["team_b"]["label"])

    strike_a = anim_state.shot_strike_t.get("team_a", 0.0) if anim_state else 0.0
    strike_b = anim_state.shot_strike_t.get("team_b", 0.0) if anim_state else 0.0
    strike_spd_a = anim_state.shot_strike_speed.get("team_a", spd_a) if anim_state else spd_a
    strike_spd_b = anim_state.shot_strike_speed.get("team_b", spd_b) if anim_state else spd_b
    # Apply arcade hammer spring-overshoot using the LIVE shot speed during strike, then settle to team max!
    disp_spd_a = spd_a
    if strike_a > 1.05:
        p = (1.60 - strike_a) / 0.55
        disp_spd_a = min(100.0, max(strike_spd_a, 1.0) * max(0.0, ease_out_back(p, overshoot=1.9)))
    elif strike_a > 0.05:
        blend = strike_a / 1.05
        disp_spd_a = blend * strike_spd_a + (1.0 - blend) * spd_a
    disp_spd_b = spd_b
    if strike_b > 1.05:
        p = (1.60 - strike_b) / 0.55
        disp_spd_b = min(100.0, max(strike_spd_b, 1.0) * max(0.0, ease_out_back(p, overshoot=1.9)))
    elif strike_b > 0.05:
        blend = strike_b / 1.05
        disp_spd_b = blend * strike_spd_b + (1.0 - blend) * spd_b

    txt_sa = f"{spd_a:.1f} km/h ({lbl_a})" if spd_a > 0 else "0 km/h"
    txt_sb = f"{spd_b:.1f} km/h ({lbl_b})" if spd_b > 0 else "0 km/h"
    draw.text((bar_left, y - 2), txt_sa, font=f_val, fill=(*(HEX_IGNITION_CORE if strike_a > 0.1 else HEX_TEXT_MAIN), 255))
    t_pwr = "Shot power gauge"
    bb_p = draw.textbbox((0, 0), t_pwr, font=f_lbl)
    draw.text((cx - (bb_p[2] - bb_p[0]) // 2, y + 3), t_pwr, font=f_lbl, fill=(*HEX_IGNITION_AMBER, 255))
    bb_sb = draw.textbbox((0, 0), txt_sb, font=f_val)
    draw.text((bar_right - (bb_sb[2] - bb_sb[0]), y - 2), txt_sb, font=f_val, fill=(*(HEX_IGNITION_CORE if strike_b > 0.1 else HEX_TEXT_MAIN), 255))

    n_segs = 16
    seg_gap = 3
    seg_w = (half_w - (n_segs - 1) * seg_gap) / n_segs
    gy1, gy2 = y + 25, y + 39
    lit_a = int(round(min(1.0, disp_spd_a / 100.0) * n_segs))
    lit_b = int(round(min(1.0, disp_spd_b / 100.0) * n_segs))

    for s_idx in range(n_segs):
        led_rgb = _high_striker_segment_color(s_idx, n_segs)
        # Team A grows outward from center -> left
        sx2 = int(round(bar_mid - 4 - s_idx * (seg_w + seg_gap)))
        sx1 = int(round(sx2 - seg_w))
        if s_idx < lit_a:
            bright = HEX_IGNITION_CORE if (strike_a > 0.1 and s_idx >= lit_a - 2) else led_rgb
            draw.rounded_rectangle([sx1, gy1, sx2, gy2], radius=2, fill=(*bright, 255))
        else:
            draw.rounded_rectangle([sx1, gy1, sx2, gy2], radius=2, fill=bar_bg)

        # Team B grows outward from center -> right
        rx1 = int(round(bar_mid + 4 + s_idx * (seg_w + seg_gap)))
        rx2 = int(round(rx1 + seg_w))
        if s_idx < lit_b:
            bright = HEX_IGNITION_CORE if (strike_b > 0.1 and s_idx >= lit_b - 2) else led_rgb
            draw.rounded_rectangle([rx1, gy1, rx2, gy2], radius=2, fill=(*bright, 255))
        else:
            draw.rounded_rectangle([rx1, gy1, rx2, gy2], radius=2, fill=bar_bg)

    # ---- 4. Bottom Kinetic Event Stage (Normal Feed vs Sliding GOOOL! Banner) ----
    stage_y1, stage_y2 = H - 102, H - 14
    draw.rounded_rectangle(
        [24, stage_y1, W - 24, stage_y2],
        radius=10,
        fill=(*HEX_FLOODLIGHT, 255),
        outline=(*HEX_HAIRLINE, 255),
        width=1,
    )

    gb_t = anim_state.goal_banner_t if anim_state else 0.0
    sb_t = anim_state.shot_banner_t if anim_state else 0.0
    if gb_t > 0.02 and anim_state is not None:
        # Kinetic GOOOL! Sweep Banner (0..0.45s slide-in, hold, 2.35..2.80s slide-out)
        elapsed = 2.80 - gb_t
        if elapsed < 0.45:
            slide = ease_out_cubic(elapsed / 0.45)
            x_off = int(round((1.0 - slide) * -W))
        elif gb_t < 0.45:
            slide = ease_out_cubic(gb_t / 0.45)
            x_off = int(round((1.0 - slide) * W))
        else:
            x_off = 0

        info = anim_state.goal_banner_info
        gteam = info.get("team_id", "team_a")
        t_rgb = col_a if gteam == "team_a" else col_b
        bx1, bx2 = 24 + x_off, W - 24 + x_off
        draw.rounded_rectangle([bx1, stage_y1, bx2, stage_y2], radius=10, fill=(32, 22, 18, 255), outline=(*HEX_IGNITION_AMBER, 255), width=2)
        # Diagonal kinetic accent bar on left edge
        draw.polygon([(bx1, stage_y1), (bx1 + 26, stage_y1), (bx1 + 12, stage_y2), (bx1, stage_y2)], fill=(*HEX_IGNITION_AMBER, 255))
        f_goal = FONTS.get("display_italic", 46)
        draw.text((bx1 + 40, stage_y1 + 10), "GOOOL!", font=f_goal, fill=(*HEX_IGNITION_CORE, 255))
        scorer = info.get("scorer", "")
        gspd = float(info.get("speed_kmh", 0.0))
        hit = info.get("hit_xyz") or (42.1, 11.5, 0.0)
        tname = t_a_disp if gteam == "team_a" else t_b_disp
        draw.text((bx1 + 220, stage_y1 + 16), f"{tname}  {scorer}   {gspd:.1f} km/h", font=FONTS.get("display", 26), fill=(*t_rgb, 255))
        draw.text(
            (bx1 + 220, stage_y1 + 52),
            f"3D Goal Plane Crossed   X {hit[0]:.2f}m   Z {hit[2]:.2f}m",
            font=FONTS.get("mono", 14),
            fill=(*HEX_TEXT_MAIN, 240),
        )
    elif sb_t > 0.02 and anim_state is not None:
        # Disciplined Shot Telemetry Card (1.75s): 5px team edge + big speed + plain outcome + decay hairline
        s_elapsed = 1.75 - sb_t
        slide_in = ease_out_cubic(min(1.0, s_elapsed / 0.28))
        slide_out = ease_out_cubic(min(1.0, sb_t / 0.25))
        x_off = int(round((1.0 - slide_in) * -140 + (1.0 - slide_out) * 140))
        sinfo = anim_state.shot_banner_info
        steam = sinfo.get("team_id", "team_a")
        t_rgb = col_a if steam == "team_a" else col_b
        outcome = str(sinfo.get("outcome", "off_target"))
        out_rgb = HEX_GREEN_OK if outcome == "on_target" else HEX_IGNITION_AMBER
        out_text = "Saved by keeper" if outcome == "on_target" else ("Blocked shot" if outcome == "blocked" else "Wide of target")

        bx1, bx2 = 24 + x_off, W - 24 + x_off
        draw.rounded_rectangle([bx1, stage_y1, bx2, stage_y2], radius=10, fill=(18, 27, 44, 255), outline=(*HEX_HAIRLINE, 255), width=1)
        draw.rectangle([bx1, stage_y1 + 8, bx1 + 5, stage_y2 - 8], fill=(*t_rgb, 255))

        sspd = float(sinfo.get("speed_kmh", 0.0))
        sdist = float(sinfo.get("distance_m", 0.0))
        sname = t_a_disp if steam == "team_a" else t_b_disp
        slbl = str(sinfo.get("shooter_label", ""))

        # Left column: crisp display speed number + unit
        f_snum = FONTS.get("display", 46)
        num_s = f"{sspd:.1f}"
        bb_sn = draw.textbbox((0, 0), num_s, font=f_snum)
        sn_w = bb_sn[2] - bb_sn[0]
        draw.text((bx1 + 26, stage_y1 + 14), num_s, font=f_snum, fill=(*HEX_TEXT_MAIN, 255))
        draw.text((bx1 + 32 + sn_w, stage_y1 + 40), "km/h", font=FONTS.get("sans_bold", 14), fill=(*out_rgb, 255))

        # Divider hairline
        div_x = bx1 + 188
        draw.line([(div_x, stage_y1 + 16), (div_x, stage_y2 - 18)], fill=(*HEX_HAIRLINE, 255), width=1)

        # Right column: shooter + outcome + distance (sentence case, zero filler)
        draw.text((div_x + 22, stage_y1 + 16), f"Shot  {sname} {slbl}".strip(), font=FONTS.get("display", 26), fill=(*t_rgb, 255))
        draw.text((div_x + 22, stage_y1 + 50), f"{out_text}   from {sdist:.1f}m", font=FONTS.get("sans", 15), fill=(*HEX_TEXT_MAIN, 235))

        # Subtle bottom decay hairline showing remaining telemetry window
        frac_rem = max(0.0, min(1.0, sb_t / 1.75))
        bar_w = int(round((bx2 - bx1 - 32) * frac_rem))
        if bar_w > 2:
            draw.rectangle([bx1 + 16, stage_y2 - 5, bx1 + 16 + bar_w, stage_y2 - 3], fill=(*out_rgb, 210))
    else:
        draw.text((40, stage_y1 + 10), "Live match feed", font=FONTS.get("sans_bold", 12), fill=(*HEX_TEXT_MUTED, 255))
        recent = frame_stat.get("recent_events", [])[-2:]
        ty = stage_y1 + 32
        f_ev_t = FONTS.get("mono", 13)
        f_ev_b = FONTS.get("sans", 14)
        for ev in reversed(recent):
            et = float(ev.get("timestamp_s", 0.0))
            emm, ess = int(et // 60), int(et % 60)
            ec = col_a if ev.get("team_id") == "team_a" else col_b
            draw.ellipse([40, ty + 5, 48, ty + 13], fill=(*ec, 255))
            draw.text((58, ty + 1), f"{emm:02d}:{ess:02d}", font=f_ev_t, fill=(*HEX_TEXT_MUTED, 255))
            draw.text((112, ty), str(ev.get("text", ""))[:66], font=f_ev_b, fill=(*HEX_TEXT_MAIN, 255))
            ty += 24

    return cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def compose_broadcast_quad(
    cam1_bgr: np.ndarray,
    cam2_bgr: np.ndarray,
    tactical_3d_bgr: np.ndarray,
    stats_panel_bgr: np.ndarray,
    *,
    out_size: tuple[int, int] = (1920, 1080),
) -> np.ndarray:
    """Compose the 2x2 Pro Broadcast Quad (CAM1 | CAM2 / 3D Tactical | Live Stats Panel)."""
    W, H = out_size
    qw, qh = W // 2, H // 2
    q1 = cv2.resize(cam1_bgr, (qw, qh), interpolation=cv2.INTER_AREA)
    q2 = cv2.resize(cam2_bgr, (qw, qh), interpolation=cv2.INTER_AREA)
    q3 = cv2.resize(tactical_3d_bgr, (qw, qh), interpolation=cv2.INTER_AREA)
    q4 = cv2.resize(stats_panel_bgr, (qw, qh), interpolation=cv2.INTER_AREA)

    quad = np.vstack([np.hstack([q1, q2]), np.hstack([q3, q4])])
    div = (HEX_HAIRLINE[2], HEX_HAIRLINE[1], HEX_HAIRLINE[0])
    cv2.line(quad, (qw, 0), (qw, H), div, 2)
    cv2.line(quad, (0, qh), (W, qh), div, 2)
    return quad
