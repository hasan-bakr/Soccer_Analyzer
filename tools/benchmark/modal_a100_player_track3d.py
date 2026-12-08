"""End-to-end Modal A100 benchmark: NVDEC + static batch=1 small.engine + optimized Track-in-3D (serial vs GPU/CPU pipeline)."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/bench")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "ultralytics==8.4.209",
        "opencv-python==4.12.0.88",
        "scipy",
        "tensorrt-cu12==10.13.3.9",
        "PyNvVideoCodec==2.2.4",
        "onnx==1.19.1",
        "onnxslim",
    )
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
)
if modal.is_local():
    image = image.add_local_dir(
        ROOT / "outputs/modal_a100_tensorrt_benchmark/inputs", "/bench/inputs"
    )
    image = image.add_local_dir(ROOT / "src/soccer_analyzer", "/bench/src/soccer_analyzer")
    adj_cal = ROOT / "assets/calibration/adjusted/cameras.json"
    if adj_cal.exists():
        image = image.add_local_file(adj_cal, "/bench/inputs/adjusted_cameras.json")

app = modal.App("soccer-player-track3d-a100")


@app.function(image=image, gpu="A100", cpu=4, memory=16384, timeout=1800)
def run():
    import logging
    import queue
    import threading
    import time

    import numpy as np
    import PyNvVideoCodec as nvc
    import torch
    from torch.nn.functional import interpolate
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    sys.path.insert(0, "/bench/src")
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.player_tracking.association import Config
    from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes
    from soccer_analyzer.player_tracking.tracker_3d import track_3d

    LOGGER.setLevel(logging.ERROR)
    torch.set_num_threads(2)

    cal_path = Path("/bench/inputs/adjusted_cameras.json")
    if not cal_path.exists():
        cal_path = Path("/bench/inputs/cameras.json")
    geometry = CameraGeometry.load(cal_path)
    assoc_cfg = Config(
        1.76, 0.08, 8, 0.025, 12, 0.45, (1.45, 2.1), 0.25,
        ground_sigma_floor_m=0.35,
        head_height_range_m=(1.15, 2.35),
    )

    # Use the prebuilt static batch=1 FP16 TensorRT engine (production reference).
    engine_path = Path("/bench/inputs/small.engine")
    model = YOLO(str(engine_path), task="detect")
    opt = dict(
        imgsz=[1728, 3072], device=0, half=True,
        conf=0.22, classes=[0, 1], verbose=False, end2end=False,
    )

    # Warmup
    model.predict(torch.zeros((1, 3, 1728, 3072), device="cuda"), **opt)
    torch.cuda.synchronize()

    sx = 3840.0 / 3072.0
    sy = 2160.0 / 1728.0
    n_pairs = 250
    fps_video = 25.0

    def extract_player_boxes(res):
        data = res.boxes.data.cpu().numpy()
        if not len(data):
            return np.empty((0, 4)), np.empty((0,)), 0
        cls = data[:, 5]
        balls = int((cls == 0).sum())
        pmask = cls == 1
        if not pmask.any():
            return np.empty((0, 4)), np.empty((0,)), balls
        p = data[pmask]
        boxes = np.column_stack((p[:, 0] * sx, p[:, 1] * sy, p[:, 2] * sx, p[:, 3] * sy))
        return boxes, p[:, 4], balls

    def run_serial():
        torch.cuda.reset_peak_memory_stats()
        files = [open(f"/bench/inputs/cam{i}.mp4", "rb") for i in (1, 2)]
        dec = [
            nvc.CreateSimpleDecoder(
                f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP
            )
            for f in files
        ]
        times = {"decode_s": 0.0, "prepare_s": 0.0, "infer_s": 0.0, "collect_s": 0.0, "views_s": 0.0, "track3d_s": 0.0}
        wall_start = time.perf_counter()
        raw_pairs = []
        ball_count = 0

        for frame_idx in range(n_pairs):
            t0 = time.perf_counter()
            images = [d.get_batch_frames(1)[0] for d in dec]
            times["decode_s"] += time.perf_counter() - t0
            pair = []
            for im in images:
                t0 = time.perf_counter()
                x = torch.from_dlpack(im)
                x = (
                    interpolate(
                        x.unsqueeze(0).float(),
                        size=(1728, 3072),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .round_()
                    .mul_(1.0 / 255.0)
                    .contiguous()
                )
                torch.cuda.synchronize()
                times["prepare_s"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                out = model.predict(x, **opt)
                torch.cuda.synchronize()
                times["infer_s"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                boxes, scores, balls = extract_player_boxes(out[0])
                ball_count += balls
                pair.append((boxes, scores))
                times["collect_s"] += time.perf_counter() - t0
            raw_pairs.append(pair)

        del dec
        for f in files:
            f.close()

        t0 = time.perf_counter()
        ticks = []
        for frame_idx, ((b1, s1), (b2, s2)) in enumerate(raw_pairs):
            ts = frame_idx / fps_video
            ticks.append((
                views_from_raw_boxes("cam1", ts, b1, scores=s1, min_score=0.22),
                views_from_raw_boxes("cam2", ts, b2, scores=s2, min_score=0.22),
            ))
        times["views_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        tracks = track_3d(geometry, ticks, assoc_cfg, enable_top_fallback=True, audit=None)
        times["track3d_s"] = time.perf_counter() - t0
        times["wall_s"] = time.perf_counter() - wall_start
        times["gpu_total_s"] = times["decode_s"] + times["prepare_s"] + times["infer_s"] + times["collect_s"]
        return times, tracks, ball_count

    def run_pipeline():
        torch.cuda.reset_peak_memory_stats()
        q: queue.Queue = queue.Queue(maxsize=16)
        gpu_times = {"gpu_total_s": 0.0, "ball_count": 0}
        exc_holder = []

        def producer():
            try:
                files = [open(f"/bench/inputs/cam{i}.mp4", "rb") for i in (1, 2)]
                dec = [
                    nvc.CreateSimpleDecoder(
                        f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP
                    )
                    for f in files
                ]
                t_gpu0 = time.perf_counter()
                balls_total = 0
                for frame_idx in range(n_pairs):
                    images = [d.get_batch_frames(1)[0] for d in dec]
                    pair = []
                    for im in images:
                        x = torch.from_dlpack(im)
                        x = (
                            interpolate(
                                x.unsqueeze(0).float(),
                                size=(1728, 3072),
                                mode="bilinear",
                                align_corners=False,
                            )
                            .round_()
                            .mul_(1.0 / 255.0)
                            .contiguous()
                        )
                        out = model.predict(x, **opt)
                        boxes, scores, balls = extract_player_boxes(out[0])
                        balls_total += balls
                        pair.append((boxes, scores))
                    q.put((frame_idx, pair))
                torch.cuda.synchronize()
                gpu_times["gpu_total_s"] = time.perf_counter() - t_gpu0
                gpu_times["ball_count"] = balls_total
                del dec
                for f in files:
                    f.close()
            except Exception as exc:
                exc_holder.append(exc)
            finally:
                q.put(None)

        def tick_stream():
            while True:
                item = q.get()
                if item is None:
                    break
                frame_idx, ((b1, s1), (b2, s2)) = item
                ts = frame_idx / fps_video
                yield (
                    views_from_raw_boxes("cam1", ts, b1, scores=s1, min_score=0.22),
                    views_from_raw_boxes("cam2", ts, b2, scores=s2, min_score=0.22),
                )

        wall_start = time.perf_counter()
        worker = threading.Thread(target=producer, daemon=True)
        worker.start()
        tracks = track_3d(geometry, tick_stream(), assoc_cfg, enable_top_fallback=True, audit=None)
        worker.join()
        wall_s = time.perf_counter() - wall_start
        if exc_holder:
            raise exc_holder[0]
        times = {
            "wall_s": wall_s,
            "gpu_total_s": gpu_times["gpu_total_s"],
        }
        return times, tracks, gpu_times["ball_count"]

    runs = []
    for mode, fn in (("serial_b1", run_serial), ("pipeline_b1", run_pipeline)):
        for trial in range(3):
            times, tracks, ball_count = fn()
            counts = defaultdict(int)
            player_frames = 0
            for hist in tracks.values():
                for step in hist:
                    counts[step.frame_index] += 1
                    player_frames += 1
            summary = dict(
                mode=mode,
                trial=trial + 1,
                n_pairs=n_pairs,
                times={k: round(v, 4) for k, v in times.items()},
                end_to_end_pair_fps=round(n_pairs / times["wall_s"], 1),
                gpu_only_pair_fps=round(n_pairs / times["gpu_total_s"], 1),
                peak_torch_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                identities=len({gid for gid, _ in tracks}),
                segments=len(tracks),
                player_frames=player_frames,
                frames_over_14=sum(c > 14 for c in counts.values()),
                max_players=max(counts.values(), default=0),
                ball_detections=ball_count,
            )
            runs.append(summary)
            print(
                f"{mode} trial={trial+1}: wall={summary['times']['wall_s']}s "
                f"({summary['end_to_end_pair_fps']} pair-fps) | "
                f"gpu={summary['times']['gpu_total_s']}s ({summary['gpu_only_pair_fps']} pair-fps) | "
                f"ids={summary['identities']} max_p={summary['max_players']}",
                flush=True,
            )

    medians = {}
    for mode in ("serial_b1", "pipeline_b1"):
        sub = [r for r in runs if r["mode"] == mode]
        entry = {
            "wall_s": round(median(r["times"]["wall_s"] for r in sub), 4),
            "gpu_total_s": round(median(r["times"]["gpu_total_s"] for r in sub), 4),
            "end_to_end_pair_fps": round(median(r["end_to_end_pair_fps"] for r in sub), 1),
            "gpu_only_pair_fps": round(median(r["gpu_only_pair_fps"] for r in sub), 1),
            "peak_torch_mib": round(median(r["peak_torch_mib"] for r in sub), 1),
            "identities": sub[0]["identities"],
            "frames_over_14": sub[0]["frames_over_14"],
            "max_players": sub[0]["max_players"],
        }
        for extra in ("decode_s", "prepare_s", "infer_s", "collect_s", "views_s", "track3d_s"):
            if extra in sub[0]["times"]:
                entry[extra] = round(median(r["times"][extra] for r in sub), 4)
        medians[mode] = entry

    return dict(
        gpu=torch.cuda.get_device_name(),
        calibration=str(cal_path),
        engine=str(engine_path),
        medians=medians,
        runs=runs,
    )


@app.local_entrypoint()
def main():
    data = run.remote()
    out = ROOT / "outputs/modal_a100_player_track3d"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results_b1.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["medians"], indent=2))
    print("Saved ->", out / "results_b1.json")
