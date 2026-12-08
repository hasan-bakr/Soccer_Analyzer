"""Run direct 3D multi-view player tracking (Track-in-3D) and optional 3-panel video."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ground_probe import align_ticks, read as read_views
from render_synced_video import VideoFrameCursor, _build_3d_background
from stability import statistics
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.player_tracking.association import Config
from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes
from soccer_analyzer.player_tracking.tracker_3d import track_3d

PALETTE = [
    (90, 230, 110),   # green
    (255, 190, 60),   # cyan-blue
    (80, 175, 255),   # orange
    (240, 100, 240),  # magenta
    (70, 240, 240),   # yellow
    (110, 110, 255),  # coral
    (255, 225, 130),  # sky
    (150, 255, 180),  # mint
    (190, 140, 255),  # pink
    (100, 210, 255),  # gold
    (255, 135, 135),  # periwinkle
    (95, 255, 200),   # spring
    (200, 200, 255),  # peach
    (255, 255, 130),  # aqua
    (140, 220, 255),  # amber
    (220, 170, 255),  # lavender
]


def _color_for_gid(gid: int):
    return PALETTE[(gid - 1) % len(PALETTE)]


def _draw_unified_camera_panel(
    frame, camera, frame_idx, raw_record, tracks_at_frame, audit_rows, assignments,
    geometry, source_t, synced_t, panel_size=(960, 540),
):
    pw, ph = panel_size
    if frame is None:
        img = np.full((ph, pw, 3), (18, 28, 28), dtype=np.uint8)
        cv2.putText(img, f"{camera.upper()} | no frame", (20, 40), 0, 0.7, (200, 200, 200), 2)
        return img

    sx, sy = pw / frame.shape[1], ph / frame.shape[0]
    img = cv2.resize(frame, (pw, ph))

    observed_count = 0
    if raw_record is not None:
        for p in raw_record["players"]:
            if not p.get("observed", True):
                continue
            observed_count += 1
            x1, y1, x2, y2 = p["bbox_xyxy_px"]
            p1 = (round(x1 * sx), round(y1 * sy))
            p2 = (round(x2 * sx), round(y2 * sy))
            gid = assignments.get((frame_idx, camera, p["track_id"]))
            if gid is not None:
                color = _color_for_gid(gid)
                label = f"G{gid}"
                thickness = 2
            else:
                color = (145, 145, 145)
                label = "-"
                thickness = 1
            cv2.rectangle(img, p1, p2, color, thickness, cv2.LINE_AA)
            cv2.putText(img, label, (p1[0], max(15, p1[1] - 4)),
                        0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (p1[0], max(15, p1[1] - 4)),
                        0, 0.45, color, 1, cv2.LINE_AA)

    for row in audit_rows:
        px_pred = (round(row["predicted_px"][0] * sx), round(row["predicted_px"][1] * sy))
        cv2.drawMarker(img, px_pred, (210, 80, 250), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
        if "measured_px" in row:
            px_meas = (round(row["measured_px"][0] * sx), round(row["measured_px"][1] * sy))
            cv2.circle(img, px_meas, 3, (240, 190, 60), -1, cv2.LINE_AA)
            if row.get("truncated"):
                cv2.circle(img, px_meas, 7, (40, 50, 255), 2, cv2.LINE_AA)

    for identity, step in tracks_at_frame:
        x, y, _, _, _ = step.state
        u, v = geometry.reproject_point(camera, (x, y, 0.0))
        if not (0 <= u < 3840 and 0 <= v < 2160):
            continue
        pt = (round(u * sx), round(v * sy))
        dot_color = _color_for_gid(identity) if step.accepted else (60, 190, 255)
        cv2.circle(img, pt, 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, pt, 3, dot_color, -1, cv2.LINE_AA)
        lbl = (pt[0] + 5, pt[1] + 6)
        cv2.putText(img, f"G{identity}", lbl, 0, 0.44, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"G{identity}", lbl, 0, 0.44, dot_color, 1, cv2.LINE_AA)

    header = f"{camera.upper()} | src {source_t:.3f}s | {observed_count} obs"
    if camera == "cam2":
        header = f"CAM2 | src {source_t:.3f}s (+20ms -> {synced_t:.3f}s) | {observed_count} obs"
    cv2.rectangle(img, (6, 6), (480 if camera == "cam2" else 310, 32), (18, 28, 28), -1)
    cv2.putText(img, header, (12, 24), 0, 0.50, (235, 245, 235), 1, cv2.LINE_AA)

    cv2.rectangle(img, (6, ph - 30), (590, ph - 6), (18, 28, 28), -1)
    cv2.putText(img, "Box+Dot: Unified G<id>  Cyan: YOLO  Purple+: UKF  RedO: trunc",
                (12, ph - 13), 0, 0.44, (235, 245, 235), 1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/player_full_v2_1500_1530"))
    parser.add_argument("--output", type=Path, default=Path("outputs/player_track3d_1500_1530"))
    parser.add_argument("--calibration", type=Path,
                        default=Path("assets/calibration/adjusted/cameras.json"))
    parser.add_argument("--sync-lock", type=Path,
                        default=Path("assets/calibration/legacy_reference/camera_sync_lock.json"))
    parser.add_argument("--render-video", action="store_true")
    parser.add_argument("--no-top-fallback", action="store_true")
    parser.add_argument("--jump-3d", action="store_true")
    parser.add_argument("--raw-boxes", action="store_true",
                        help="Build views directly from raw boxes via views_from_raw_boxes (skips local track IDs)")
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
    config = Config(
        1.76, .08, 8, .025, 12, .45, (1.45, 2.1), .25,
        ground_sigma_floor_m=0.35,
        head_height_range_m=(1.15, 2.35),
    )
    if args.raw_boxes:
        def _read_raw(cam):
            out = []
            for rec in raw_records[cam]:
                seen = [p for p in rec["players"] if p.get("observed", True)]
                boxes = [p["bbox_xyxy_px"] for p in seen]
                scores = [p.get("confidence", 1.0) for p in seen]
                out.append(views_from_raw_boxes(cam, rec["timestamp_s"], boxes, scores=scores))
            return out
        raw_ticks = list(zip(*(_read_raw(cam) for cam in cameras), strict=True))
    else:
        raw_ticks = list(zip(*(read_views(args.input, cam) for cam in cameras), strict=True))
    ticks, sync = align_ticks(args.input, cameras, raw_ticks, args.sync_lock, config.sync_tolerance_s)

    audit = []
    assignments = {}
    t0 = time.perf_counter()
    tracks = track_3d(
        geometry, ticks, config,
        enable_top_fallback=not args.no_top_fallback,
        enable_jump_3d=args.jump_3d,
        audit=audit, assignments=assignments,
    )
    elapsed_s = time.perf_counter() - t0

    counts = defaultdict(int)
    for history in tracks.values():
        for step in history:
            counts[step.frame_index] += 1

    px = np.array([r["pixel_error"] for r in audit]) if audit else np.array([0.0])
    em = np.array([r["error_m"] for r in audit]) if audit else np.array([0.0])
    dual_sd2 = np.array([r["stereo_d2"] for r in audit if r["dual"] and r["stereo_d2"] is not None])
    summary = dict(
        frames=len(ticks),
        elapsed_s=round(elapsed_s, 3),
        fps=round(len(ticks) / max(elapsed_s, 1e-9), 1),
        **statistics(tracks),
        sync=sync,
        frames_over_14=sum(n > 14 for n in counts.values()),
        max_players=max(counts.values(), default=0),
        pixel_err_p50_p90_p95=[round(float(x), 1) for x in np.percentile(px, [50, 90, 95])],
        meter_err_p50_p90_p95=[round(float(x), 3) for x in np.percentile(em, [50, 90, 95])],
        dual_stereo_d2_le12_pct=round(float(100.0 * (dual_sd2 <= 12.0).mean()), 1) if len(dual_sd2) else 0.0,
        dual_stereo_d2_median=round(float(np.median(dual_sd2)), 1) if len(dual_sd2) else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "camera_errors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in audit))
    print(json.dumps(summary, indent=2))

    if not args.render_video:
        return

    lock = json.loads(args.sync_lock.read_text())
    offset = float(lock["cam2_to_cam1_offset_s"])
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

    video_out = args.output / "player_track3d_synced.mp4"
    canvas_w, canvas_h = 1920, 1140
    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (canvas_w, canvas_h))
    bg_color = (32, 32, 20)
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

            p1 = _draw_unified_camera_panel(
                f1, "cam1", frame_idx, rec1, steps, a1, assignments, geometry, t1_src, t1_src
            )
            p2 = _draw_unified_camera_panel(
                f2, "cam2", frame_idx, rec2, steps, a2, assignments, geometry, t2_src, t2_sync
            )

            canvas = np.full((canvas_h, canvas_w, 3), bg_color, dtype=np.uint8)
            canvas[0:540, 0:960] = p1
            canvas[0:540, 960:1920] = p2

            panel_3d = bg_3d.copy()
            for identity, step in steps:
                x, y, _, _, _ = step.state
                base, label = project_3d(x, y, 0.0), project_3d(x, y, 0.65)
                color = _color_for_gid(identity) if step.accepted else (60, 190, 255)
                cv2.circle(panel_3d, base, 5, (15, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(panel_3d, base, 4, color, -1, cv2.LINE_AA)
                cv2.line(panel_3d, base, label, color, 1, cv2.LINE_AA)
                cv2.putText(panel_3d, str(identity), label, 0, 0.42, color, 1, cv2.LINE_AA)
            cv2.putText(panel_3d, f"{tick_t:.3f}s  |  {len(steps)} players (Track-in-3D)",
                        (24, 36), 0, 0.72, (230, 245, 235), 2, cv2.LINE_AA)
            cv2.putText(panel_3d, "Green: measurement support   Amber: smoothed gap",
                        (24, 576), 0, 0.50, (230, 245, 235), 1, cv2.LINE_AA)
            canvas[540:1140, x_3d:x_3d + panel_3d.shape[1]] = panel_3d
            writer.write(canvas)
    finally:
        writer.release()
        c1_cursor.close()
        c2_cursor.close()
    print(f"Rendered Track-in-3D synced video -> {video_out}")


if __name__ == "__main__":
    main()
