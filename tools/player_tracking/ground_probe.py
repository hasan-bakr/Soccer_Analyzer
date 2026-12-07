"""Run a posture-independent, ground-only fusion probe on the reference clip."""

import argparse
from dataclasses import replace
from math import isfinite
from statistics import median
from functools import partial
from collections import defaultdict
import json
from pathlib import Path

from stability import CameraGeometry, Config, Measurement, View, fuse, statistics, render, render_camera
from soccer_analyzer.player_tracking.continuous import update
from soccer_analyzer.player_tracking.stitch import stitch_local_records


def intersects(first, second):
    left = max(first[0], second[0])
    right = min(first[2], second[2])
    top = max(first[1], second[1])
    bottom = min(first[3], second[3])
    return right > left and bottom > top


def read(root, camera, *, geometry=None, stitch=False):
    path = root / f"{camera}.jsonl"
    measurement = Measurement(None, True, False, ("u_c", "v_bot"), False)
    records = [json.loads(line) for line in path.open()]
    remap = {}
    if stitch:
        proj = None
        if geometry is not None:
            def proj(pixel):
                return geometry.field_to_world_xy(geometry.project_ground_point(camera, pixel))
        remap = stitch_local_records(records, ground_project=proj)
    for tick in records:
        seen = [p for p in tick["players"] if p["observed"]]
        yield [
            View(camera, remap.get(p["track_id"], p["track_id"]), tick["timestamp_s"],
                 tuple(p["bbox_xyxy_px"]), measurement,
                 any(intersects(p["bbox_xyxy_px"], q["bbox_xyxy_px"])
                     for q in seen if q is not p),
                 tuple(tuple(q["bbox_xyxy_px"]) for q in seen
                       if q is not p and q["bbox_xyxy_px"][3] > p["bbox_xyxy_px"][3]))
            for p in seen
        ]


def align_ticks(root, cameras, ticks, lock_path, tolerance):
    lock = json.loads(lock_path.read_text())
    if lock["schema"] != "soccer_analyzer_camera_sync_v1" or lock["reference_camera"] != "cam1":
        raise ValueError("Unsupported camera sync lock")
    for camera in cameras:
        anchor = lock["anchors"][camera]
        source = Path(anchor["source"]).stat()
        if (source.st_size, source.st_mtime_ns) != (anchor["source_size_bytes"], anchor["source_mtime_ns"]):
            raise ValueError(f"Recording changed since sync lock: {camera}")
    offset = float(lock["cam2_to_cam1_offset_s"])
    if not isfinite(offset):
        raise ValueError("Invalid camera correction")
    left, right = zip(*ticks, strict=True)
    a, b = [[json.loads(line)["timestamp_s"] for line in (root / f"{cam}.jsonl").open()]
            for cam in cameras]
    assert len(a) == len(left) and len(b) == len(right)
    corrected = [t + offset for t in b]
    right = [[replace(view, timestamp_s=view.timestamp_s + offset) for view in group] for group in right]
    aligned, residual = [], []
    i = j = 0
    single = [0, 0]
    while i < len(a) or j < len(b):
        if i < len(a) and j < len(b) and abs(a[i] - corrected[j]) <= tolerance:
            residual.append(abs(a[i] - corrected[j]))
            aligned.append((left[i], right[j]))
            i, j = i + 1, j + 1
        elif j == len(b) or (i < len(a) and a[i] < corrected[j]):
            aligned.append((left[i], []))
            single[0] += 1
            i += 1
        else:
            aligned.append(([], right[j]))
            single[1] += 1
            j += 1
    return aligned, dict(cam2_offset_ms=offset*1000, paired_frames=len(residual),
                         single_camera_frames=single,
                         median_residual_ms=median(residual)*1000 if residual else None,
                         max_residual_ms=max(residual)*1000 if residual else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/player_unknown_crouch_1500_1530"))
    parser.add_argument("--output", type=Path, default=Path("outputs/player_ground_probe_1500_1530"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--sync-lock", type=Path)
    parser.add_argument("--calibration", type=Path,
                        default=Path("assets/calibration/legacy_reference/cameras.json"))
    parser.add_argument("--stitch", action="store_true")
    args = parser.parse_args()
    if args.sync_lock and args.render:
        parser.error("Use a numerical run with --sync-lock; synced video requires indexed camera frames")
    cameras = ("cam1", "cam2")
    geometry = CameraGeometry.load(args.calibration)
    ticks = list(zip(*(read(args.input, cam, geometry=geometry, stitch=args.stitch) for cam in cameras), strict=True))
    config = Config(
        1.76, .08, 8, .025, 12, .45, (1.45, 2.1), .25,
        ground_sigma_floor_m=0.60,
        head_height_range_m=(1.15, 2.35),
        min_cost_margin=1.5,
    )
    sync = None
    if args.sync_lock:
        ticks, sync = align_ticks(args.input, cameras, ticks, args.sync_lock, config.sync_tolerance_s)
    audit = []
    tracks = fuse(geometry, ticks, config, continuous_update=partial(update, audit=audit),
                  required_lock_frames=8)
    pairs = [(a,b) for a,b in zip(audit,audit[1:])
             if a["dual"] and b["dual"] and a["overlap"] and b["overlap"]
             and a["camera"] != b["camera"] and a["stereo_d2"] == b["stereo_d2"]
             and abs(a["time"]-b["time"]) <= .025]
    example = min(pairs, key=lambda pair: abs(pair[0]["time"] - 1502.411), default=None)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(frames=len(ticks), **statistics(tracks), overlap_example=example)
    counts = defaultdict(int)
    for history in tracks.values():
        for step in history:
            counts[step.frame_index] += 1
    summary.update(sync=sync, frames_over_14=sum(n > 14 for n in counts.values()),
                   max_players=max(counts.values(), default=0))
    (output/"summary.json").write_text(json.dumps(summary, indent=2))
    (output/"camera_errors.jsonl").write_text("".join(json.dumps(row)+"\n" for row in audit))
    with (output / "missing_camera.jsonl").open("w") as stream:
        for (identity, _), history in tracks.items():
            for step in history:
                if step.missing_camera:
                    stream.write(json.dumps(dict(global_id=identity, frame=step.frame_index,
                                                 **step.missing_camera)) + "\n")
    if args.render:
        times = [[json.loads(line)["timestamp_s"] for line in (args.input / f"{cam}.jsonl").open()]
                 for cam in cameras]
        scene = json.loads(Path("assets/scenes/futsal_final_v1/scene.json").read_text())
        render(scene, tracks, list(map(max, zip(*times, strict=True))), output / "players_3d.mp4")
        for index, cam in enumerate(cameras):
            by_time = defaultdict(list)
            for row in audit:
                if row["camera"] == cam:
                    by_time[round(row["time"], 3)].append(row)
            for history in tracks.values():
                for step in history:
                    gap = step.missing_camera
                    if gap and gap["camera"] == cam:
                        by_time[round(gap["timestamp_s"], 3)].append(
                            {"predicted_px": gap["predicted_px"]})
            render_camera(geometry, cam, zip(times[index], (t[index] for t in ticks), strict=True),
                          tracks, args.input / f"{cam}.mp4", output / f"{cam}.mp4", audit=by_time)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
