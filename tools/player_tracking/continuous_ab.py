"""Compare posture and continuous bbox fusion on the same local observations."""

import argparse
import json

import numpy as np
from pathlib import Path

from stability import CameraGeometry, Config, View, Measurement, Posture, fuse, read_views, statistics, render, render_camera
from soccer_analyzer.player_tracking.continuous import update
from soccer_analyzer.player_tracking.identity import StereoIdentities
from soccer_analyzer.player_tracking.association import associate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-continuous", type=Path)
    args = parser.parse_args()
    root = Path("outputs/player_unknown_crouch_1500_1530")
    cameras = ("cam1", "cam2")
    frames = [read_views(root / f"{camera}.jsonl", camera) for camera in cameras]
    baseline = [(a[1], b[1]) for a, b in zip(*frames, strict=True)]
    continuous = []
    measurement = Measurement(Posture.NONE, True, True, ("u_c", "v_top", "v_bot"), True)
    for camera in cameras:
        with (root / f"{camera}.jsonl").open() as stream:
            records = map(json.loads, stream)
            continuous.append([
                [View(camera, p["track_id"], tick["timestamp_s"], tuple(p["bbox_xyxy_px"]), measurement)
                 for p in tick["players"] if p["observed"]]
                for tick in records
            ])
    g = CameraGeometry.load("assets/calibration/legacy_reference/cameras.json")
    config = Config(1.76, .08, 8, .025, 12, .45, (1.45, 2.1), .25)
    continuous_ticks = list(zip(*continuous, strict=True))
    if args.render_continuous:
        output = args.render_continuous
        output.mkdir(parents=True, exist_ok=True)
        tracks = fuse(g, continuous_ticks, config, association_ticks=baseline,
                      continuous_update=update)
        timestamps = [max(a[0], b[0]) for a, b in zip(*frames, strict=True)]
        scene = json.loads(Path("assets/scenes/futsal_final_v1/scene.json").read_text())
        render(scene, tracks, timestamps, output / "players_3d.mp4")
        for camera, camera_frames in zip(cameras, frames, strict=True):
            source = Path("outputs/player_review_1500_1530") / f"{camera}.mp4"
            render_camera(g, camera, camera_frames, tracks, source, output / f"{camera}.mp4")
        (output / "summary.json").write_text(json.dumps(statistics(tracks), indent=2))
        return
    original = fuse(g, baseline, config)
    print("Baseline", statistics(original), flush=True)
    alternative = fuse(g, continuous_ticks, config,
                       association_ticks=baseline, continuous_update=update)
    windows = set(range(100, 125)) | set(range(300, 325)) | set(range(550, 575))
    identity = StereoIdentities()
    for i, (left, right) in enumerate(baseline):
        identity.update(i, associate(g, left, right, config))
    references = {}
    for i in windows:
        for view in baseline[i][1]:
            if view.measurement.has_valid_bot:
                key = identity.global_id(1, view.track_id)
                if key is not None:
                    x0, _, x1, bottom = view.bbox_xyxy_px
                    references[key, i] = np.array([(x0 + x1) / 2, bottom])

    def hide_cam2(ticks):
        return [(left, [] if i in windows else right)
                for i, (left, right) in enumerate(ticks)]

    hidden_original = fuse(g, hide_cam2(baseline), config, association_ticks=baseline)
    hidden_alternative = fuse(g, hide_cam2(list(zip(*continuous, strict=True))), config,
                              association_ticks=baseline, continuous_update=update)

    def errors(tracks):
        result = {}
        for (key, _), segment in tracks.items():
            for step in segment:
                index = (key, step.frame_index)
                if index in references:
                    estimate = g.reproject_point("cam2", (*step.state[:2], 0))
                    error = float(np.linalg.norm(estimate - references[index]))
                    if np.isfinite(error):
                        result[index] = error
        return result

    old_errors, new_errors = map(errors, (hidden_original, hidden_alternative))
    common = sorted(old_errors.keys() & new_errors.keys())

    def paired_stats(values):
        return dict(coverage=len(values),
                    median_px=float(np.median([values[key] for key in common])),
                    p95_px=float(np.percentile([values[key] for key in common], 95)))

    validation = dict(reference_count=len(references), paired_count=len(common),
                      posture=paired_stats(old_errors), continuous=paired_stats(new_errors))
    print("Held-out", validation, flush=True)
    summary = {"frames": len(baseline), "posture": statistics(original),
               "continuous": statistics(alternative), "held_out_cam2": validation}
    output = Path("outputs/player_continuous_ab_1500_1530")
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
