"""Render a local player tracking review clip from calibrated native footage."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
from math import dist
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.player_tracking.evidence import build_evidence
from soccer_analyzer.player_tracking.local import LocalPlayerTracker
from soccer_analyzer.player_tracking.merged_boxes import remove_merged_boxes
from soccer_analyzer.player_tracking.posture import classify


def bottom_center(box):
    return (box[0] + box[2]) / 2, box[3]


def upright(box):
    return (box[3] - box[1]) > 1.85 * (box[2] - box[0])


def ground(geometry, camera, box):
    try:
        return geometry.field_to_world_xy(
            geometry.project_ground_point(camera, bottom_center(box)))
    except ValueError:
        return None


def covers_foot(box, foot):
    x, y = foot
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def review(model, path, camera, geometry, args):
    reader = cv2.VideoCapture(str(path))
    fps = reader.get(cv2.CAP_PROP_FPS)
    if not reader.isOpened() or fps <= 0:
        raise RuntimeError(f"Cannot read {path}")
    reader.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    writer = cv2.VideoWriter(str(args.output / f"{camera}.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080)) if args.render else None
    other_times, other_points = [], []
    sync_offset_s = 0.0
    if args.sync_lock:
        lock = json.loads(args.sync_lock.read_text())
        sync_offset_s = float(lock["cam2_to_cam1_offset_s"])
    if args.stereo_observations:
        other = "cam2" if camera == "cam1" else "cam1"
        other_shift = sync_offset_s if other == "cam2" else 0.0
        with (args.stereo_observations / f"{other}.jsonl").open() as stream:
            for record in map(json.loads, stream):
                other_times.append(record["timestamp_s"] + other_shift)
                points = [ground(geometry, other, row["bbox_xyxy_px"])
                          for row in record["players"] if row["observed"]]
                other_points.append([point for point in points if point is not None])
    prior = {}
    hits = Counter()
    confirmed = set()
    counts = Counter()
    frame_count = 0
    stationary_crouch_recovered = 0
    try:
        if writer is not None and not writer.isOpened():
            raise RuntimeError("Cannot open review output")
        with (args.output / f"{camera}.jsonl").open("w") as stream:
            while True:
                available, frame = reader.read()
                if not available:
                    raise RuntimeError(f"Video ended after {frame_count} frames")
                stamp = reader.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if stamp < args.start - 0.001:
                    continue
                if stamp >= args.start + args.duration - 0.001:
                    break
                if frame_count == 0:
                    def project_foot(pixel):
                        return geometry.field_to_world_xy(geometry.project_ground_point(camera, pixel))

                    tracker = LocalPlayerTracker(
                        camera, frame.shape[:2], high_score=0.40, ground_project=project_foot,
                        coast_on_ambiguity=args.coast_on_ambiguity,
                    )
                other_classes = [i for i, name in model.names.items()
                                 if name.lower() in {"player", "person", "players"}]
                if len(other_classes) != 1:
                    raise ValueError(f"Expected a player class, found {model.names}")
                result = model.predict(frame, imgsz=args.imgsz, conf=0.10, classes=other_classes,
                                       device=0, half=True, verbose=False)[0]
                detections = [dict(box=row[:4], score=row[4])
                              for row in result.boxes.data.cpu().tolist()]
                points = ()
                if other_times:
                    stamp_sync = stamp + (sync_offset_s if camera == "cam2" else 0.0)
                    right = bisect_left(other_times, stamp_sync)
                    nearest = min((i for i in (right - 1, right) if 0 <= i < len(other_times)),
                                  key=lambda i: abs(other_times[i] - stamp_sync))
                    if abs(other_times[nearest] - stamp_sync) <= .025:
                        points = other_points[nearest]
                count_before = len(detections)
                primary = [d for d in detections if d["score"] >= .22]
                weak = [d for d in detections if d["score"] < .22]
                detections = remove_merged_boxes(primary, project=project_foot, other_ground=points) + weak
                counts["MERGED_BOX_REMOVED"] += count_before - len(detections)
                rows = tracker.update(detections, stamp)
                observed = [row for row in rows if row["observed"]]
                preview = cv2.resize(frame, (1920, 1080)) if writer else None
                sx, sy = 1920 / frame.shape[1], 1080 / frame.shape[0]
                accepted = []
                for row in rows:
                    key = row["track_id"]
                    box = row["bbox_xyxy_px"]
                    previous = prior.get(key)
                    state = None
                    if row["observed"]:
                        hits[key] += 1
                        if hits[key] >= 2:
                            confirmed.add(key)
                    elif key not in confirmed:
                        hits.pop(key, None)

                    if key not in confirmed:
                        if row["observed"]:
                            prior[key] = row
                        continue
                    if previous:
                        old_box = previous["bbox_xyxy_px"]
                        old_foot = bottom_center(old_box)
                        anchor = ground(geometry, camera, old_box) if upright(old_box) else None
                        foreground = [
                            other["bbox_xyxy_px"] for other in observed
                            if other["track_id"] != key
                            and upright(other["bbox_xyxy_px"])
                            and other["bbox_xyxy_px"][3] > old_foot[1] + 12
                            and covers_foot(other["bbox_xyxy_px"], old_foot)
                        ]
                        if not row["observed"] and args.posture_diagnostics:
                            elapsed = stamp - previous["timestamp_s"]
                            projected = ground(geometry, camera, box)
                            if (not foreground or anchor is None or projected is None
                                    or dist(anchor, projected) > args.max_player_speed * elapsed):
                                continue
                        elif row["observed"] and args.posture_diagnostics:
                            # A crossing higher in the image may leave the foot visible.
                            bottom_rose = old_foot[1] - box[3] > 12
                            evidence = build_evidence(
                                row, previous, geometry, expected_ground_xy_m=anchor,
                                foreground_boxes=foreground if bottom_rose else (),
                                edge_strip_fraction=0.2, occlusion_coverage=0.45,
                                ground_tolerance_px=24, elevated_min_height_m=0.2)
                            state = classify(evidence, edge_tolerance_px=12, prone_max_ratio=1.05,
                                             prone_min_width_m=0.95, standing_min_ratio=1.85)
                            if state and state.posture == "CROUCH" and evidence.top_delta_px <= 12:
                                stationary_crouch_recovered += 1
                    label = (
                        (str(state.posture) if state else "UNKNOWN")
                        if row["observed"] and args.posture_diagnostics
                        else ("OBSERVED" if row["observed"] else "PREDICTED")
                    )
                    counts[label] += 1
                    accepted.append(row)
                    if row["observed"]:
                        prior[key] = row
                    if args.posture_diagnostics:
                        row["posture"] = label
                        row["measurement_rows"] = state.rows if state else ()
                    elif row["observed"]:
                        row["measurement_rows"] = ("u_c", "v_bot")
                    if preview is None:
                        continue
                    x1, y1, x2, y2 = map(round, (box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy))
                    color = ((80, 210, 80) if label == "NONE" else
                             (160, 160, 160) if label == "PREDICTED" else
                             (0, 190, 255) if label == "UNKNOWN" else (255, 180, 50))
                    cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
                    for edge, y in (("v_top", y1), ("v_bot", y2)):
                        if edge in row.get("measurement_rows", ()):
                            cv2.line(preview, (x1, y), (x2, y), (255, 255, 255), 3)
                    caption = f"{key} {label}"
                    position = (x1, max(16, y1 - 4))
                    cv2.putText(preview, caption, position, 0, .45, (0, 0, 0), 3)
                    cv2.putText(preview, caption, position, 0, .45, color, 1)
                active = {row["track_id"] for row in rows}
                prior = {key: value for key, value in prior.items() if key in active}
                hits = Counter({key: value for key, value in hits.items() if key in active})
                confirmed.intersection_update(active)
                if writer is not None:
                    cv2.putText(preview, f"{camera} | {stamp:.3f}s | {len(observed)} observed",
                                (20, 36), 0, .8, (255, 255, 255), 2)
                    writer.write(preview)
                stream.write(json.dumps(dict(timestamp_s=stamp, players=accepted)) + "\n")
                frame_count += 1
                if frame_count % 125 == 0:
                    print(camera, frame_count, flush=True)
    finally:
        reader.release()
        if writer is not None:
            writer.release()
    summary = dict(frames=frame_count, fps=fps, counts=dict(counts))
    if args.posture_diagnostics:
        summary.update(stationary_crouch_recovered=stationary_crouch_recovered,
                       unknown_with_previous_crouch_rule=counts["UNKNOWN"] + stationary_crouch_recovered)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--stereo-observations", type=Path, help="Other-camera JSONL detections from an earlier pass")
    parser.add_argument("--posture-diagnostics", action="store_true")
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--imgsz", type=int, default=1920)
    parser.add_argument("--max-player-speed", type=float, default=9.0,
                        help="Experimental prediction speed ceiling in m/s")
    parser.add_argument("--calibration", type=Path,
                        default=Path("assets/calibration/legacy_reference/cameras.json"))
    parser.add_argument("--sync-lock", type=Path)
    parser.add_argument("--coast-on-ambiguity", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from ultralytics import YOLO

    model = YOLO("assets/models/best_ball_f1_epoch34_inference.pt")
    geometry = CameraGeometry.load(args.calibration)
    summary = {}
    for camera in ("cam1", "cam2"):
        video = Path("data/input_videos/legacy_4k") / f"full_match_{camera}.mp4"
        summary[camera] = review(model, video, camera, geometry, args)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
