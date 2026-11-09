#!/usr/bin/env python3
"""Run YOLO ball + player interaction tracking on a local video."""
import argparse
import collections
from dataclasses import asdict
import datetime
import hashlib
import json
import logging
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if __package__:
    from .tracker import BallTracker, PlayerLinker, SceneCut, Settings
else:
    from tracker import BallTracker, PlayerLinker, SceneCut, Settings


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="Local video")
    p.add_argument("--ball-model", type=Path, default=ROOT/"assets/models/just_ball/best_2010_medium_1920_review4000_v3.pt")
    p.add_argument("--player-model", type=Path, default=ROOT/"assets/models/assemble/best_2905_nano_1920_ball_player_original.pt")
    p.add_argument("--ball-class", default="ball")
    p.add_argument("--player-class", default="player")
    p.add_argument("--start", type=float, default=0, help="Start seconds")
    p.add_argument("--duration", type=float, help="Seconds to process; omit for the remainder")
    p.add_argument("--output-dir", type=Path, help="New or empty directory; existing results are never overwritten")
    p.add_argument("--ball-imgsz", type=int, default=1920)
    p.add_argument("--player-imgsz", type=int, default=1920)
    p.add_argument("--high", type=float, default=.4)
    p.add_argument("--low", type=float, default=.1)
    p.add_argument("--player-conf", type=float, default=.25)
    p.add_argument("--free-gap", type=float, default=.2, help="Maximum free-flight gap in seconds")
    p.add_argument("--interaction-gap", type=float, default=0., help="Interaction timeout seconds; 0 disables timeout")
    p.add_argument("--max-speed", type=float, default=600., help="Baseline motion allowance in1920-equivalent pixels/second; expands with measured speed")
    p.add_argument("--weak-timeout", type=float, default=.6)
    p.add_argument("--player-gap", type=float, default=.12, help="Player track retention in seconds")
    p.add_argument("--gate-radius", type=float, default=100., help="Strong ball motion gate in1920-equivalent pixels")
    p.add_argument("--player-every", type=int, default=1, help="Detect players every N frames; larger values may miss contact")
    p.add_argument("--device", default="auto", help="auto, cpu, or CUDA index such as 0")
    p.add_argument("--fp32", action="store_true", help="Disable default CUDA FP16")
    p.add_argument("--no-video", action="store_true", help="Save JSON results only")
    p.add_argument("--no-player-context", action="store_true", help="Ball-only tracking; do not load player model")
    p.add_argument("--save-candidates", action="store_true", help="Include all detector candidates and player boxes in JSONL")
    p.add_argument("--scene-cut-correlation", type=float, default=.35)
    p.add_argument("--no-scene-cut", action="store_true")
    p.add_argument("--fps", type=float, help="Fallback FPS if the container FPS is missing or incorrect")
    return p.parse_args()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def class_id(model, wanted):
    names = dict(enumerate(model.names)) if isinstance(model.names, list) else model.names
    if wanted.isdigit():
        value = int(wanted)
        if value in names:
            return value
    for key, name in names.items():
        if name.lower() == wanted.lower():
            return key
    raise ValueError(f"Class {wanted!r} not found; model classes: {names}")


def point_to_normalized(tracking, width, height):
    """Coordinate source and inference resolution are independent of tracker coordinates."""
    output = dict(tracking)
    if tracking["point"] is not None:
        output["point_normalized"] = [tracking["point"][0]/width, tracking["point"][1]/height]
    else:
        output["point_normalized"] = None
    for field in ("ball_box", "interaction_box", "measurement_box"):
        b = tracking[field]
        output[field+"_normalized"] = None if b is None else [b[0]/width, b[1]/height, b[2]/width, b[3]/height]
    return output


def paint(image, state, source_seconds, show_players=False):
    import cv2
    import numpy as np
    view = image.copy()
    color = (0, 255, 0) if state["status"] == "measured_high" else (
        (255, 255, 0) if state["status"] == "measured_low" else (0, 165, 255))
    if state["displayed"] and state["status"] == "interaction_region":
        x, y, X, Y = map(round, state["interaction_box"])
        color = (255, 180, 0)
        for a in range(x, X, 12):
            cv2.line(view, (a, y), (min(a+6, X), y), color, 2)
            cv2.line(view, (a, Y), (min(a+6, X), Y), color, 2)
        for a in range(y, Y, 12):
            cv2.line(view, (x, a), (x, min(a+6, Y)), color, 2)
            cv2.line(view, (X, a), (X, min(a+6, Y)), color, 2)
        cv2.putText(view, f"possible interaction / track P{state['context_player_id']}",
                    (max(2, x-10), max(65, y-10)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
    elif state["displayed"] and state["point"] is not None:
        x, y, X, Y = map(round, state["ball_box"])
        cx, cy = map(round, state["point"])
        radius = max(12, round(max(X-x, Y-y)/2)+3)
        if state["status"] == "predicted":
            for a in range(0, 360, 60):
                cv2.ellipse(view, (cx, cy), (radius, radius), 0, a, a+30, color, 2, cv2.LINE_AA)
        else:
            cv2.rectangle(view, (x, y), (X, Y), color, 2)
            cv2.circle(view, (cx, cy), radius, color, 2, cv2.LINE_AA)
    # Header wraps on narrow/portrait videos.
    cv2.rectangle(view, (0, 0), (view.shape[1], 58), (20, 20, 20), -1)
    line = f"{source_seconds:.3f}s | {state['status']} | ball track {state['track_id']}"
    cv2.putText(view, line, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(view, "Green: detected | Cyan: weak | Orange: predicted | Blue body: possible interaction",
                (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .43, (220, 220, 220), 1, cv2.LINE_AA)
    return view


def main():
    args = arguments()
    cfg = Settings(high=args.high, low=args.low, free_gap=args.free_gap,
                   interaction_gap=args.interaction_gap, max_speed=args.max_speed, weak_timeout=args.weak_timeout,
                   player_gap=args.player_gap, max_gate=args.gate_radius).validate()
    for p in (args.source, args.ball_model):
        if not p.is_file():
            raise FileNotFoundError(p)
    if not args.no_player_context and not args.player_model.is_file():
        raise FileNotFoundError(args.player_model)
    if not math.isfinite(args.start) or args.start < 0 or (args.duration is not None and (
            not math.isfinite(args.duration) or args.duration <= 0)):
        raise ValueError("Require start >= 0 and duration > 0")
    if min(args.ball_imgsz, args.player_imgsz) <= 0 or args.ball_imgsz % 32 or args.player_imgsz % 32:
        raise ValueError("Input sizes must be positive multiples of32")
    if args.player_every < 1 or not 0 < args.player_conf <= 1 or not -1 <= args.scene_cut_correlation <= 1:
        raise ValueError("Invalid player or scene-cut settings")
    if not args.no_video and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required unless --no-video is selected")

    import cv2
    import numpy as np
    import torch
    deps = ROOT/"tools/temporal_yolo26_colab/deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    class HalfWarning(logging.Filter):
        def filter(self, record):
            return not ("half" in record.getMessage() and "deprecated" in record.getMessage())
    LOGGER.addFilter(HalfWarning())
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    cuda = str(device).lower() != "cpu"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu")
    half = cuda and not args.fp32

    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.source}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Video has no usable FPS; provide --fps")
    if args.player_every > 1 and (args.player_every-1)/fps > cfg.player_gap:
        cap.release()
        raise ValueError("Player interval exceeds retention; reduce --player-every or increase --player-gap")
    first = round(args.start*fps)
    limit = None if args.duration is None else max(1, round(args.duration*fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, image = cap.read()
    if not ok:
        cap.release()
        raise ValueError("No frame at requested start")
    h0, w0 = image.shape[:2]
    factor = 1920/max(w0, h0)
    width, height = max(2, round(w0*factor/2)*2), max(2, round(h0*factor/2)*2)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.output_dir or ROOT/"outputs/tracking"/f"{args.source.stem}_{stamp}"
    if out.exists() and any(out.iterdir()):
        cap.release()
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  tracker=asdict(cfg), source=str(args.source.resolve()),
                  source_bytes=args.source.stat().st_size, source_mtime_ns=args.source.stat().st_mtime_ns,
                  ball_weights_sha256=digest(args.ball_model),
                  player_weights_sha256=None if args.no_player_context else digest(args.player_model),
                  fps=fps, start_frame=first, source_size=[w0, h0], tracking_size=[width, height],
                  precision="FP16" if half else "FP32", device=device,
                  torch=torch.__version__, timestamp_policy="monotonic decoder POS_MSEC, fallback frame/fps",
                  position_policy="interaction_region has no exact ball point; player track IDs are not jersey numbers")
    (out/"config.json").write_text(json.dumps(config, indent=2))
    encoder = None
    counts = collections.Counter()
    cut_count = processed = fallback_count = 0
    point_runs = region_runs = 0
    previous_point = previous_region = False
    log = (out/"frames.jsonl").open("w")
    started = time.monotonic()
    error = None
    model_seconds = []
    first_time = last_time = previous_time = None
    try:
        ball_model = YOLO(str(args.ball_model))
        ball_class = class_id(ball_model, args.ball_class)
        player_model = None if args.no_player_context else YOLO(str(args.player_model))
        player_class = None if player_model is None else class_id(player_model, args.player_class)
        config["ball_class_id"] = ball_class
        config["player_class_id"] = player_class
        (out/"config.json").write_text(json.dumps(config, indent=2))
        tracker = BallTracker((width, height), cfg)
        linker = PlayerLinker(cfg.player_gap)
        cuts = SceneCut(args.scene_cut_correlation)
        if not args.no_video:
            encoder = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
                 "-threads", "4", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(out/"tracked.partial.mp4")], stdin=subprocess.PIPE)

        with torch.inference_mode():
            while ok and (limit is None or processed < limit):
                if image.shape[:2] != (h0, w0):
                    raise RuntimeError("Frame size changed inside the video")
                index = first+processed
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                valid_time = math.isfinite(timestamp) and timestamp >= 0 and not (timestamp == 0 and index > 0) and (
                    previous_time is None or timestamp > previous_time)
                if not valid_time or args.fps is not None:
                    timestamp = index/fps if previous_time is None else previous_time+1/fps
                    fallback_count += 1
                seconds = 1/fps if previous_time is None else timestamp-previous_time
                discontinuity = seconds > 1.
                view = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                cut = False if args.no_scene_cut else cuts.step(view)
                if cut or discontinuity:
                    tracker.reset()
                    linker.reset()
                    cut_count += 1
                previous_time = timestamp
                if first_time is None:
                    first_time = timestamp
                last_time = timestamp

                def detect(model, image_size, threshold, class_number, max_det):
                    result = model.predict(image, imgsz=image_size, rect=True, conf=threshold,
                                           classes=[class_number], max_det=max_det, device=device,
                                           half=half, verbose=False)[0]
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    scale = np.array([width/w0, height/h0, width/w0, height/h0])
                    return sorted([dict(box=(b*scale).tolist(), score=float(s))
                                   for b, s in zip(boxes, scores)], key=lambda d: d["score"], reverse=True)

                begin = time.monotonic()
                balls = detect(ball_model, args.ball_imgsz, args.low, ball_class, 100)
                player_dets = None
                if player_model is not None and (processed % args.player_every == 0 or cut):
                    player_dets = detect(player_model, args.player_imgsz, args.player_conf, player_class, 50)
                model_seconds.append(time.monotonic()-begin)
                players = linker.step(player_dets, seconds) if player_model is not None else []
                state = tracker.step(balls, players, seconds)
                counts[state["status"]] += 1
                has_point = state["displayed"] and state["point"] is not None
                has_region = state["displayed"] and state["status"] == "interaction_region"
                point_runs += int(has_point and not previous_point)
                region_runs += int(has_region and not previous_region)
                previous_point, previous_region = has_point, has_region
                record = dict(source_frame=index, source_seconds=timestamp, delta_seconds=seconds,
                              scene_reset=cut or discontinuity,
                              tracker=point_to_normalized(state, width, height))
                if args.save_candidates:
                    record.update(ball_candidates=balls, players=players)
                log.write(json.dumps(record)+"\n")
                if encoder is not None:
                    encoder.stdin.write(paint(view, state, timestamp).tobytes())
                processed += 1
                if processed % 25 == 0:
                    log.flush()
                    print(f"{processed} frames | source {timestamp:.2f}s | {processed/max(time.monotonic()-started,1e-6):.1f} processed FPS",
                          flush=True)
                if limit is not None and processed >= limit:
                    break
                ok, image = cap.read()
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("Video encoder failed")
            (out/"tracked.partial.mp4").rename(out/"tracked.mp4")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        cap.release()
        log.close()
        if encoder is not None and encoder.poll() is None:
            if not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.wait()
        elapsed = time.monotonic()-started
        summary = dict(status="failed" if error else "complete", error=error, frames=processed,
                       source_first_seconds=first_time, source_last_seconds=last_time,
                       output_fps=fps, scene_resets=cut_count, timestamp_fallback_frames=fallback_count,
                       states=dict(counts),
                       measured_frames=counts["measured_high"]+counts["measured_low"],
                       free_prediction_frames=counts["predicted"],
                       interaction_region_frames=counts["interaction_region"],
                       point_runs=point_runs, interaction_region_runs=region_runs,
                       wall_seconds=elapsed, processing_fps=processed/max(elapsed, 1e-6),
                       median_models_ms=statistics.median(model_seconds[3:])*1000 if len(model_seconds)>3 else None,
                       note="No ground truth: frame counts are not accuracy. Blue player regions are hypotheses; their ball point is null.",
                       output_dir=str(out.resolve()))
        (out/"summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
