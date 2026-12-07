"""Render a synced 3-panel (CAM1 | CAM2 / 3D pitch) player fusion review video."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ground_probe import align_ticks, read as read_views
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.player_tracking.association import Config
from soccer_analyzer.player_tracking.continuous import update
from soccer_analyzer.player_tracking.fusion import fuse


def _build_3d_background(scene, width=1067, height=600):
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#142020")
    ax = fig.add_axes([.015, .05, .97, .88], projection="3d", computed_zorder=False)
    ax.set_facecolor("#142020")
    points = scene["field_points"]
    solid = scene["wall_goal_points"]

    def face(vertices, color, zorder):
        ax.add_collection3d(Poly3DCollection([vertices], facecolors=color, zorder=zorder))

    ring = ["1", "14", "15", "16", "24", "21", "20", "25", "12", "11", "6", "10", "7", "2"]
    face([(*points[key][:2], -.03) for key in ring], "#376c50", 1)
    for edge in scene["field_edges"]:
        ax.plot(*np.array([points[edge["a"]], points[edge["b"]]]).T,
                color="#f1f3e7", linewidth=1.4, zorder=5)
    wall_h = scene["wall_display_height_m"]
    for edge in scene["visible_wall_edges"]:
        a, b = (np.array(solid[edge[key]]) for key in ("a", "b"))
        up = np.array([0, 0, wall_h])
        face([a, b, b + up, a + up], "#783b4b", 2)
    for edge in scene["goal_edges"]:
        ax.plot(*np.array([solid[edge[key]] for key in ("a", "b")]).T,
                color="#f1f3e7", linewidth=2, zorder=7)
    ax.set(xlim=(-3, 45), ylim=(-3, 26.3), zlim=(-.1, 8))
    ax.set_box_aspect((48, 29.3, 9))
    ax.view_init(35, -58)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    fig.canvas.draw()
    background = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    projection = ax.get_proj()

    def pixel(x, y, z):
        u, v, _ = proj3d.proj_transform(x, y, z, projection)
        px, py = ax.transData.transform((u, v))
        return round(px), round(background.shape[0] - py)

    plt.close(fig)
    return background, pixel


class VideoFrameCursor:
    """Sequentially read frames matching target timestamps from a 4K source video."""

    def __init__(self, video_path: Path, start_s: float):
        self.reader = cv2.VideoCapture(str(video_path))
        if not self.reader.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.reader.set(cv2.CAP_PROP_POS_MSEC, max(0.0, (start_s - 0.5) * 1000.0))
        self.current_t = -1.0
        self.current_frame = None

    def get(self, target_t: float):
        while self.current_t < target_t - 0.002:
            ok, frame = self.reader.read()
            if not ok:
                break
            self.current_t = self.reader.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            self.current_frame = frame
        return self.current_frame

    def close(self):
        self.reader.release()


def _draw_camera_panel(frame, camera, raw_record, tracks_at_frame, audit_rows, geometry,
                       source_t, synced_t, panel_size=(960, 540)):
    pw, ph = panel_size
    if frame is None:
        img = np.full((ph, pw, 3), (18, 28, 28), dtype=np.uint8)
        cv2.putText(img, f"{camera.upper()} | no frame", (20, 40), 0, 0.7, (200, 200, 200), 2)
        return img

    sx, sy = pw / frame.shape[1], ph / frame.shape[0]
    img = cv2.resize(frame, (pw, ph))

    # Draw local YOLO/tracker boxes
    observed_count = 0
    if raw_record is not None:
        for p in raw_record["players"]:
            x1, y1, x2, y2 = p["bbox_xyxy_px"]
            p1 = (round(x1 * sx), round(y1 * sy))
            p2 = (round(x2 * sx), round(y2 * sy))
            obs = p.get("observed", True)
            if obs:
                observed_count += 1
                color = (220, 195, 70)
                label = f"#{p['track_id']}"
            else:
                color = (150, 150, 150)
                label = f"P#{p['track_id']}"
            cv2.rectangle(img, p1, p2, color, 1, cv2.LINE_AA)
            cv2.putText(img, label, (p1[0], max(14, p1[1] - 4)),
                        0, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, label, (p1[0], max(14, p1[1] - 4)),
                        0, 0.40, color, 1, cv2.LINE_AA)

    # Draw audit markers (YOLO bottom cyan, UKF prior purple cross, truncated red ring)
    for row in audit_rows:
        px_pred = (round(row["predicted_px"][0] * sx), round(row["predicted_px"][1] * sy))
        cv2.drawMarker(img, px_pred, (210, 80, 250), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
        if "measured_px" in row:
            px_meas = (round(row["measured_px"][0] * sx), round(row["measured_px"][1] * sy))
            cv2.circle(img, px_meas, 3, (240, 190, 60), -1, cv2.LINE_AA)
            if row.get("truncated"):
                cv2.circle(img, px_meas, 7, (40, 50, 255), 2, cv2.LINE_AA)

    # Draw final fused & smoothed G markers
    for identity, step in tracks_at_frame:
        x, y, _, _, _ = step.state
        u, v = geometry.reproject_point(camera, (x, y, 0.0))
        if not (0 <= u < 3840 and 0 <= v < 2160):
            continue
        pt = (round(u * sx), round(v * sy))
        color = (90, 230, 110) if step.accepted else (60, 190, 255)
        cv2.circle(img, pt, 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, pt, 3, color, -1, cv2.LINE_AA)
        lbl = (pt[0] + 5, pt[1] + 6)
        cv2.putText(img, f"G{identity}", lbl, 0, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"G{identity}", lbl, 0, 0.44, color, 1, cv2.LINE_AA)

    # Header & footer overlays
    header = f"{camera.upper()} | src {source_t:.3f}s | {observed_count} obs"
    if camera == "cam2":
        header = f"CAM2 | src {source_t:.3f}s (+20ms -> {synced_t:.3f}s) | {observed_count} obs"
    cv2.rectangle(img, (6, 6), (480 if camera == "cam2" else 310, 32), (18, 28, 28), -1)
    cv2.putText(img, header, (12, 24), 0, 0.50, (235, 245, 235), 1, cv2.LINE_AA)

    cv2.rectangle(img, (6, ph - 30), (540, ph - 6), (18, 28, 28), -1)
    cv2.putText(img, "Cyan: YOLO  Purple+: UKF prior  RedO: trunc  G: final",
                (12, ph - 13), 0, 0.45, (235, 245, 235), 1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/player_two_of_three_1500_1530"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/player_two_of_three_1500_1530/fusion_v2_ab/player_fusion_v2_synced.mp4"))
    parser.add_argument("--sync-lock", type=Path,
                        default=Path("assets/calibration/legacy_reference/camera_sync_lock.json"))
    parser.add_argument("--calibration", type=Path,
                        default=Path("assets/calibration/legacy_reference/cameras.json"))
    parser.add_argument("--stitch", action="store_true")
    parser.add_argument("--cam1-video", type=Path,
                        default=Path("data/input_videos/legacy_4k/full_match_cam1.mp4"))
    parser.add_argument("--cam2-video", type=Path,
                        default=Path("data/input_videos/legacy_4k/full_match_cam2.mp4"))
    args = parser.parse_args()

    cameras = ("cam1", "cam2")
    raw_records = {
        cam: [json.loads(line) for line in (args.input / f"{cam}.jsonl").open()]
        for cam in cameras
    }
    geometry = CameraGeometry.load(args.calibration)
    raw_ticks = list(zip(*(read_views(args.input, cam, geometry=geometry, stitch=args.stitch) for cam in cameras), strict=True))
    config = Config(
        1.76, .08, 8, .025, 12, .45, (1.45, 2.1), .25,
        ground_sigma_floor_m=0.60,
        head_height_range_m=(1.15, 2.35),
        min_cost_margin=1.5,
    )
    lock = json.loads(args.sync_lock.read_text())
    offset = float(lock["cam2_to_cam1_offset_s"])

    # Align ticks identically to ground_probe.py, tracking source record indices too.
    ticks, sync = align_ticks(args.input, cameras, raw_ticks, args.sync_lock, config.sync_tolerance_s)
    a_times = [r["timestamp_s"] for r in raw_records["cam1"]]
    b_times = [r["timestamp_s"] + offset for r in raw_records["cam2"]]
    aligned_idx = []
    i = j = 0
    while i < len(a_times) or j < len(b_times):
        if i < len(a_times) and j < len(b_times) and abs(a_times[i] - b_times[j]) <= config.sync_tolerance_s:
            aligned_idx.append((i, j))
            i, j = i + 1, j + 1
        elif j == len(b_times) or (i < len(a_times) and a_times[i] < b_times[j]):
            aligned_idx.append((i, None))
            i += 1
        else:
            aligned_idx.append((None, j))
            j += 1
    assert len(aligned_idx) == len(ticks)

    audit = []
    tracks = fuse(geometry, ticks, config, continuous_update=partial(update, audit=audit),
                  required_lock_frames=8)

    by_frame = defaultdict(list)
    for (identity, _), segment in tracks.items():
        for step in segment:
            by_frame[step.frame_index].append((identity, step))

    audit_by_cam_time = {"cam1": defaultdict(list), "cam2": defaultdict(list)}
    for row in audit:
        audit_by_cam_time[row["camera"]][round(row["time"], 3)].append(row)

    scene = json.loads(Path("assets/scenes/futsal_final_v1/scene.json").read_text())
    bg_3d, project_3d = _build_3d_background(scene, width=1067, height=600)

    c1_cursor = VideoFrameCursor(args.cam1_video, raw_records["cam1"][0]["timestamp_s"])
    c2_cursor = VideoFrameCursor(args.cam2_video, raw_records["cam2"][0]["timestamp_s"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas_w, canvas_h = 1920, 1140
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {args.output}")

    bg_color = (32, 32, 20)  # #142020 in BGR
    x_3d = (canvas_w - bg_3d.shape[1]) // 2

    try:
        for frame_idx, (idx1, idx2) in enumerate(aligned_idx):
            rec1 = raw_records["cam1"][idx1] if idx1 is not None else None
            rec2 = raw_records["cam2"][idx2] if idx2 is not None else None
            t1_src = rec1["timestamp_s"] if rec1 is not None else 0.0
            t2_src = rec2["timestamp_s"] if rec2 is not None else 0.0
            t2_sync = t2_src + offset if rec2 is not None else 0.0
            tick_t = max(t1_src if rec1 else 0.0, t2_sync if rec2 else 0.0)

            f1 = c1_cursor.get(t1_src) if rec1 is not None else None
            f2 = c2_cursor.get(t2_src) if rec2 is not None else None

            steps = by_frame[frame_idx]
            a1 = audit_by_cam_time["cam1"].get(round(t1_src, 3), ()) if rec1 is not None else ()
            a2 = audit_by_cam_time["cam2"].get(round(t2_sync, 3), ()) if rec2 is not None else ()

            p1 = _draw_camera_panel(f1, "cam1", rec1, steps, a1, geometry, t1_src, t1_src)
            p2 = _draw_camera_panel(f2, "cam2", rec2, steps, a2, geometry, t2_src, t2_sync)

            canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
            canvas[0:540, 0:960] = p1
            canvas[0:540, 960:1920] = p2

            panel_3d = bg_3d.copy()
            for identity, step in steps:
                x, y, _, _, _ = step.state
                base, label = project_3d(x, y, 0.0), project_3d(x, y, 0.65)
                color = (90, 230, 110) if step.accepted else (60, 190, 255)
                cv2.circle(panel_3d, base, 5, (15, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(panel_3d, base, 4, color, -1, cv2.LINE_AA)
                cv2.line(panel_3d, base, label, color, 1, cv2.LINE_AA)
                cv2.putText(panel_3d, str(identity), label, 0, 0.42, color, 1, cv2.LINE_AA)
            cv2.putText(panel_3d, f"{tick_t:.3f}s  |  {len(steps)} players",
                        (24, 36), 0, 0.72, (230, 245, 235), 2, cv2.LINE_AA)
            cv2.putText(panel_3d, "Green: measurement support   Amber: smoothed gap",
                        (24, 576), 0, 0.50, (230, 245, 235), 1, cv2.LINE_AA)
            canvas[540:1140, x_3d:x_3d + panel_3d.shape[1]] = panel_3d
            writer.write(canvas)
    finally:
        writer.release()
        c1_cursor.close()
        c2_cursor.close()

    print(f"Rendered {len(aligned_idx)} synced frames -> {args.output}")


if __name__ == "__main__":
    main()
