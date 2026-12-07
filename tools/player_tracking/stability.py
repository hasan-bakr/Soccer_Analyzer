"""Measure player fusion stability and render the approved scene geometry."""

import argparse
from collections import defaultdict
from dataclasses import replace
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

from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.player_tracking.association import Config, View
from soccer_analyzer.player_tracking.fusion import fuse
from soccer_analyzer.player_tracking.posture import Measurement, Posture


def read_views(path, camera):
    frames = []
    with path.open() as stream:
        for line in stream:
            frame = json.loads(line)
            views = []
            for player in frame["players"]:
                rows = tuple(player["measurement_rows"])
                if not player["observed"] or not rows:
                    continue
                posture = Posture(player["posture"])
                measurement = Measurement(
                    posture, "v_bot" in rows and posture != Posture.JUMP,
                    "v_top" in rows and posture != Posture.JUMP, rows, posture == Posture.NONE,
                )
                views.append(View(camera, player["track_id"], frame["timestamp_s"],
                                  tuple(player["bbox_xyxy_px"]), measurement))
            frames.append((frame["timestamp_s"], views))
    return frames


def statistics(tracks):
    steps = [step for segment in tracks.values() for step in segment]
    speeds = []
    for segment in tracks.values():
        for a, b in zip(segment, segment[1:]):
            dt = b.timestamp_s - a.timestamp_s
            if b.frame_index == a.frame_index + 1 and dt > 0:
                speeds.append(float(np.linalg.norm(b.state[:2] - a.state[:2]) / dt))
    return dict(identities=len({key[0] for key in tracks}), segments=len(tracks),
                player_frames=len(steps), unsupported_frames=sum(not s.accepted for s in steps),
                speed_p95_m_s=float(np.percentile(speeds, 95)) if speeds else None,
                speed_over_9_m_s=sum(speed > 9 for speed in speeds))


def render(scene, tracks, timestamps, destination, *, marker_radius=4):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#142020")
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
    height = scene["wall_display_height_m"]
    for edge in scene["visible_wall_edges"]:
        a, b = (np.array(solid[edge[key]]) for key in ("a", "b"))
        up = np.array([0, 0, height])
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

    indexed = defaultdict(list)
    for (identity, _), segment in tracks.items():
        for step in segment:
            indexed[step.frame_index].append((identity, step))

    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"),
                             1 / np.median(np.diff(timestamps)), (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot open video encoder")
    try:
        for i, timestamp in enumerate(timestamps):
            frame = background.copy()
            for identity, step in indexed[i]:
                x, y, _, _, _ = step.state
                base, label = pixel(x, y, 0), pixel(x, y, .65)
                color = (90, 230, 110) if step.accepted else (60, 190, 255)
                cv2.circle(frame, base, marker_radius + 1, (15, 25, 25), -1)
                cv2.circle(frame, base, marker_radius, color, -1)
                cv2.line(frame, base, label, color, 1, cv2.LINE_AA)
                cv2.putText(frame, str(identity), label, 0, .42, color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"{timestamp:.3f}s  |  {len(indexed[i])} players",
                        (30, 42), 0, .8, (230, 245, 235), 2)
            cv2.putText(frame, "Green: measurement support   Amber: smoothed gap",
                        (30, 687), 0, .55, (230, 245, 235), 1, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
        plt.close(fig)


def render_camera(geometry, camera, frames, tracks, source, destination, *, audit=None):
    """Draw final ground positions back into the corresponding source view."""
    by_frame = defaultdict(list)
    for (identity, _), segment in tracks.items():
        for step in segment:
            by_frame[step.frame_index].append((identity, step))

    reader = cv2.VideoCapture(str(source))
    size = (1920, 1080)
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    try:
        if not reader.isOpened() or not writer.isOpened():
            raise RuntimeError(f"Cannot open camera review for {camera}")
        for index, (timestamp, views) in enumerate(frames):
            ok, image = reader.read()
            if not ok:
                raise RuntimeError(f"{camera} review ended at frame {index}")
            image = cv2.resize(image, size)
            if audit is not None:
                for row in audit.get(round(timestamp, 3), ()):
                    predicted = tuple(round(v / 2) for v in row["predicted_px"])
                    if "measured_px" in row:
                        measured = tuple(round(v / 2) for v in row["measured_px"])
                        cv2.circle(image, measured, 4, (240, 190, 60), -1)
                    cv2.drawMarker(image, predicted, (210, 80, 250), cv2.MARKER_CROSS, 13, 2)
            for identity, step in by_frame[index]:
                x, y, _, _, _ = step.state
                u, v = geometry.reproject_point(camera, (x, y, 0))
                if not (0 <= u < 3840 and 0 <= v < 2160):
                    continue
                point = (round(u / 2), round(v / 2))
                color = (90, 230, 110) if step.accepted else (60, 190, 255)
                cv2.circle(image, point, 6, (0, 0, 0), -1)
                cv2.circle(image, point, 4, color, -1)
                label = (point[0] + 7, point[1] + 10)
                cv2.putText(image, f"G{identity}", label, 0, .55, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, f"G{identity}", label, 0, .55, color, 2, cv2.LINE_AA)
            cv2.rectangle(image, (8, 1023), (660, 1070), (18, 28, 28), -1)
            cv2.putText(image, f"{timestamp:.3f}s | "+("Cyan: YOLO   Purple: UKF prior   G: final" if audit is not None else "G = fusion ID at projected ground point"),
                        (18, 1053), 0, .62, (240, 245, 235), 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        reader.release()
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-clips", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    geometry = CameraGeometry.load("assets/calibration/legacy_reference/cameras.json")
    scene = json.loads(Path("assets/scenes/futsal_final_v1/scene.json").read_text())
    first, second = [read_views(args.input / f"{name}.jsonl", name) for name in ("cam1", "cam2")]
    ticks = [(a[1], b[1]) for a, b in zip(first, second, strict=True)]
    config = Config(1.76, .08, 8, .025, 12, .45, (1.45, 2.1), .25)
    baseline = fuse(geometry, ticks, config)
    timestamps = [max(a[0], b[0]) for a, b in zip(first, second, strict=True)]
    render(scene, baseline, timestamps, args.output / "players_3d.mp4")
    if args.camera_clips:
        for camera, frames in zip(("cam1", "cam2"), (first, second), strict=True):
            render_camera(geometry, camera, frames, baseline,
                          args.camera_clips / f"{camera}.mp4",
                          args.output / f"{camera}_fusion.mp4")
        return
    rng = np.random.default_rng(42)
    corrupted = []
    for index, (left, right) in enumerate(ticks):
        altered = []
        for view in right:
            if 250 <= index < 275:
                continue
            dx, dy = rng.normal(0, 4, 2)
            x0, y0, x1, y1 = view.bbox_xyxy_px
            altered.append(replace(view, bbox_xyxy_px=(x0+dx, y0+dy, x1+dx, y1+dy)))
        corrupted.append((left, altered))
    stressed = fuse(geometry, corrupted, config)
    summary = {"frames": len(ticks), "original": statistics(baseline),
               "stress": statistics(stressed),
               "stress_setup": "Cam2 4 px Gaussian box translation and 25 frames withheld"}
    (args.output / "stability.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
