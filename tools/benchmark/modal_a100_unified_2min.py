"""2-minute (3,000 stereo 4K pairs) unified Ball + Player tracking & 3-panel HD video on Modal A100."""

from collections import defaultdict, deque
import json
from pathlib import Path
import sys

import modal

ROOT = Path("/bench") if Path("/bench").exists() else Path(__file__).resolve().parents[2]
OUT_VOL = modal.Volume.from_name("soccer-unified-2min-out", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "ultralytics==8.4.209",
        "opencv-python==4.12.0.88",
        "scipy",
        "matplotlib",
        "tensorrt-cu12==10.13.3.9",
        "PyNvVideoCodec==2.2.4",
        "onnx==1.19.1",
        "onnxslim",
    )
    .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
)
if modal.is_local() and not Path("/bench").exists():
    image = (
        image
        .add_local_dir(ROOT / "outputs/modal_a100_unified_2min/inputs", "/bench/clip")
        .add_local_file(
            ROOT / "outputs/modal_a100_tensorrt_benchmark/inputs/small.engine",
            "/bench/assets/small.engine",
        )
        .add_local_file(
            ROOT / "outputs/modal_a100_tensorrt_benchmark/inputs/final_3d.png",
            "/bench/assets/final_3d.png",
        )
        .add_local_file(
            ROOT / "assets/calibration/adjusted/cameras.json",
            "/bench/assets/cameras.json",
        )
        .add_local_file(
            ROOT / "assets/scenes/futsal_final_v1/scene.json",
            "/bench/assets/scene.json",
        )
        .add_local_dir(ROOT / "src/soccer_analyzer", "/bench/src/soccer_analyzer")
    )

app = modal.App("soccer-unified-2min-a100")

PALETTE = [
    (90, 230, 110),
    (255, 190, 60),
    (80, 175, 255),
    (240, 100, 240),
    (70, 240, 240),
    (110, 110, 255),
    (255, 225, 130),
    (150, 255, 180),
    (190, 140, 255),
    (100, 210, 255),
    (255, 135, 135),
    (95, 255, 200),
    (200, 200, 255),
    (255, 255, 130),
    (140, 220, 255),
    (220, 170, 255),
]


def _color_for_gid(gid: int):
    return PALETTE[(gid - 1) % len(PALETTE)]


def _player_worker(cal_path_str: str, in_q, out_q):
    """Separate OS process for Player Track-in-3D (zero GIL contention with GPU)."""
    import time

    sys.path.insert(0, "/bench/src")
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes
    from soccer_analyzer.player_tracking.tracker_3d import track_3d
    from soccer_analyzer.unified import DEFAULT_PLAYER_CONFIG

    geometry = CameraGeometry.load(cal_path_str)
    views_s = 0.0
    t_start = None

    def tick_stream():
        nonlocal views_s, t_start
        while True:
            item = in_q.get()
            if item is None:
                break
            if t_start is None:
                t_start = time.perf_counter()
            frame_idx, ts, b1, s1, b2, s2 = item
            tv = time.perf_counter()
            v1 = views_from_raw_boxes("cam1", ts, b1, scores=s1, min_score=0.22)
            v2 = views_from_raw_boxes("cam2", ts, b2, scores=s2, min_score=0.22)
            views_s += time.perf_counter() - tv
            yield (v1, v2)

    assignments = {}
    tracks = track_3d(
        geometry,
        tick_stream(),
        DEFAULT_PLAYER_CONFIG,
        enable_top_fallback=True,
        audit=None,
        assignments=assignments,
    )
    elapsed_s = time.perf_counter() - (t_start or time.perf_counter())
    compact_tracks = {
        key: [(s.frame_index, s.timestamp_s, s.accepted, s.state[:2].tolist()) for s in hist]
        for key, hist in tracks.items()
    }
    out_q.put((compact_tracks, assignments, elapsed_s, views_s))


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=16384,
    timeout=2400,
    volumes={"/out": OUT_VOL},
)
def run(n_pairs: int = 3000):
    import logging
    import multiprocessing as mp
    import subprocess
    import time

    import cv2
    import numpy as np
    import PyNvVideoCodec as nvc
    import torch
    from torch.nn.functional import interpolate
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    sys.path.insert(0, "/bench/src")
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes
    from soccer_analyzer.unified import load_wall_bounds, track_ball_offline

    LOGGER.setLevel(logging.ERROR)
    torch.set_num_threads(2)

    cal_path = Path("/bench/assets/cameras.json")
    geometry = CameraGeometry.load(cal_path)

    model = YOLO("/bench/assets/small.engine", task="detect")
    opt = dict(
        imgsz=[1728, 3072], device=0, half=True,
        conf=0.22, classes=[0, 1], verbose=False, end2end=False,
    )
    model.predict(torch.zeros((1, 3, 1728, 3072), device="cuda"), **opt)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    sx = 3840.0 / 3072.0
    sy = 2160.0 / 1728.0
    fps_video = 25.0
    ball_conf = 0.50

    ctx = mp.get_context("spawn")
    in_q = ctx.Queue(maxsize=64)
    out_q = ctx.Queue()
    worker = ctx.Process(target=_player_worker, args=(str(cal_path), in_q, out_q))
    worker.start()

    files = [open(f"/bench/clip/cam{i}.mp4", "rb") for i in (1, 2)]
    dec = [
        nvc.CreateSimpleDecoder(
            f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP
        )
        for f in files
    ]

    t_wall0 = time.perf_counter()
    t_decode = t_prep = t_infer = t_collect = 0.0
    ball_rows = []
    raw_boxes_all = []
    actual_pairs = 0

    for frame_idx in range(n_pairs):
        ts = frame_idx / fps_video
        t0 = time.perf_counter()
        b_imgs = [d.get_batch_frames(1) for d in dec]
        if any(len(b) == 0 for b in b_imgs):
            break
        images = [b[0] for b in b_imgs]
        t_decode += time.perf_counter() - t0
        actual_pairs += 1

        pair_dets = []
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
            t_prep += time.perf_counter() - t0

            t0 = time.perf_counter()
            out = model.predict(x, **opt)
            torch.cuda.synchronize()
            t_infer += time.perf_counter() - t0

            t0 = time.perf_counter()
            data = out[0].boxes.data.cpu().numpy()
            if len(data):
                data[:, 0] *= sx
                data[:, 1] *= sy
                data[:, 2] *= sx
                data[:, 3] *= sy
            pair_dets.append(data)
            t_collect += time.perf_counter() - t0

        t0 = time.perf_counter()
        obs = []
        p_pair = []
        for cam_name, data in zip(("cam1", "cam2"), pair_dets):
            if len(data):
                cls = data[:, 5]
                bmask = (cls == 0) & (data[:, 4] >= ball_conf)
                if bmask.any():
                    balls = data[bmask]
                    x1, y1, x2, y2, conf, _ = balls[int(np.argmax(balls[:, 4]))]
                    obs.append({
                        "camera_id": cam_name,
                        "pixel_xy": [float((x1 + x2) * 0.5), float((y1 + y2) * 0.5)],
                        "confidence": float(conf),
                    })
                pmask = cls == 1
                if pmask.any():
                    p = data[pmask]
                    p_pair.append((p[:, :4].copy(), p[:, 4].copy()))
                else:
                    p_pair.append((np.empty((0, 4)), np.empty((0,))))
            else:
                p_pair.append((np.empty((0, 4)), np.empty((0,))))

        row = {"timestamp_s": ts, "observations": obs}
        if len(obs) == 2:
            a, b = obs[0]["pixel_xy"], obs[1]["pixel_xy"]
            xyz = geometry.triangulate_ball_point(a, b)
            if xyz is not None and geometry.triangulation_reprojection_error(a, b, xyz)["max"] < 100.0:
                row["stereo_seed"] = [
                    float(xyz[0]),
                    float(xyz[1]),
                    max(0.0, float(xyz[2] * geometry.z_height_sign)),
                ]
        ball_rows.append(row)
        raw_boxes_all.append(pair_dets)
        in_q.put((frame_idx, ts, p_pair[0][0], p_pair[0][1], p_pair[1][0], p_pair[1][1]))
        t_collect += time.perf_counter() - t0

        if actual_pairs % 500 == 0:
            dt = time.perf_counter() - t_wall0
            print(f"GPU progress: {actual_pairs}/{n_pairs} pairs ({actual_pairs/dt:.1f} pair-fps)", flush=True)

    in_q.put(None)
    gpu_total_s = time.perf_counter() - t_wall0
    del dec
    for f in files:
        f.close()

    print(f"GPU done in {gpu_total_s:.2f}s ({actual_pairs/gpu_total_s:.1f} pair-fps). Waiting for Player worker...", flush=True)
    compact_tracks, player_assignments, player_worker_s, views_s = out_q.get()
    worker.join()

    player_positions_by_frame: dict[int, list[tuple[float, float]]] = {}
    for hist in compact_tracks.values():
        for f_idx, _, _, xy in hist:
            player_positions_by_frame.setdefault(f_idx, []).append((float(xy[0]), float(xy[1])))

    wall_bounds_xy = load_wall_bounds("/bench/assets/scene.json")
    print(f"Running player-aware Ball IMM-UKF (wall_bounds_xy={wall_bounds_xy})...", flush=True)
    t_ball0 = time.perf_counter()
    ball_frames = track_ball_offline(
        geometry,
        ball_rows,
        player_positions_by_frame=player_positions_by_frame,
        wall_bounds_xy=wall_bounds_xy,
    )
    ball_s = time.perf_counter() - t_ball0
    wall_s = time.perf_counter() - t_wall0

    counts = defaultdict(int)
    player_frames = 0
    for hist in compact_tracks.values():
        for f_idx, _, _, _ in hist:
            counts[f_idx] += 1
            player_frames += 1

    ball_valid = sum(
        r.get("offline", {}).get("smoothed_x", r.get("xyz_m")) is not None
        for r in ball_frames
    )
    ball_offline = sum(bool(r.get("offline_applied")) for r in ball_frames)
    print(
        f"Tracking DONE: wall={wall_s:.2f}s ({actual_pairs/wall_s:.1f} pair-fps) | "
        f"players={player_worker_s:.2f}s (ids={len({g for g,_ in compact_tracks})}, over14={sum(c>14 for c in counts.values())}, max={max(counts.values(), default=0)}) | "
        f"ball={ball_s:.2f}s ({ball_valid}/{actual_pairs})",
        flush=True,
    )

    # Render unified 2-minute 3-panel HD video directly to Modal Volume
    t_render0 = time.perf_counter()
    by_frame = defaultdict(list)
    for (gid, _), hist in compact_tracks.items():
        for f_idx, ts, accepted, xy in hist:
            by_frame[f_idx].append((gid, accepted, xy))

    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import proj3d

    scene_bg = cv2.resize(cv2.imread("/bench/assets/final_3d.png"), (960, 600))
    fig = Figure(figsize=(16, 10), dpi=60)
    ax = fig.add_axes([0.015, 0.09, 0.97, 0.79], projection="3d", computed_zorder=False)
    ax.set(xlim=(-3, 45), ylim=(-3, 26.3), zlim=(-0.1, 8))
    ax.set_box_aspect((48, 29.3, 9))
    ax.view_init(35, -58)
    ax.set_proj_type("ortho")
    ax.apply_aspect()
    proj_matrix = ax.get_proj()

    def project_3d(x, y, z):
        p = proj3d.proj_transform(x, y, z, proj_matrix)
        px, py = ax.transData.transform(p[:2])
        return (480 + round(float(px)), 600 - round(float(py)))

    video_path = Path("/out/unified_2min.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1920x1140", "-r", str(fps_video), "-i", "-",
            "-c:v", "libx264", "-threads", "4", "-preset", "fast",
            "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(video_path),
        ],
        stdin=subprocess.PIPE,
    )

    files = [open(f"/bench/clip/cam{i}.mp4", "rb") for i in (1, 2)]
    dec = [
        nvc.CreateSimpleDecoder(
            f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP
        )
        for f in files
    ]

    ball_trail_3d = deque(maxlen=20)
    ball_trail_2d = {"cam1": deque(maxlen=12), "cam2": deque(maxlen=12)}
    bg_color = tuple(int(c) for c in scene_bg[0, 0])

    try:
        for frame_idx in range(actual_pairs):
            ts = frame_idx / fps_video
            images = [d.get_batch_frames(1)[0] for d in dec]
            panels = []
            ball_row = ball_frames[frame_idx]
            ball_xyz = ball_row.get("offline", {}).get("smoothed_x", ball_row.get("xyz_m"))
            p_steps = by_frame[frame_idx]

            for cam_idx, (cam_name, im) in enumerate(zip(("cam1", "cam2"), images)):
                t_im = torch.from_dlpack(im).unsqueeze(0).float()
                small = interpolate(t_im, size=(540, 960), mode="bilinear", align_corners=False)
                rgb = small.squeeze(0).byte().permute(1, 2, 0).cpu().numpy()
                panel = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                dets = raw_boxes_all[frame_idx][cam_idx]
                if len(dets):
                    for row in dets[dets[:, 5] == 0]:
                        if row[4] >= ball_conf:
                            cv2.rectangle(
                                panel,
                                (round(row[0] / 4), round(row[1] / 4)),
                                (round(row[2] / 4), round(row[3] / 4)),
                                (0, 235, 255), 2, cv2.LINE_AA,
                            )
                    p_dets = dets[dets[:, 5] == 1]
                    views = views_from_raw_boxes(
                        cam_name, ts, p_dets[:, :4], scores=p_dets[:, 4], min_score=0.22
                    )
                    for v in views:
                        x1, y1, x2, y2 = v.bbox_xyxy_px
                        p1 = (round(x1 / 4), round(y1 / 4))
                        p2 = (round(x2 / 4), round(y2 / 4))
                        gid = player_assignments.get((frame_idx, cam_name, v.track_id))
                        if gid is not None:
                            color = _color_for_gid(gid)
                            label = f"G{gid}"
                            thick = 2
                        else:
                            color = (145, 145, 145)
                            label = "-"
                            thick = 1
                        cv2.rectangle(panel, p1, p2, color, thick, cv2.LINE_AA)
                        cv2.putText(panel, label, (p1[0], max(15, p1[1] - 4)),
                                    0, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                        cv2.putText(panel, label, (p1[0], max(15, p1[1] - 4)),
                                    0, 0.45, color, 1, cv2.LINE_AA)

                for gid, accepted, xy in p_steps:
                    u, v = geometry.reproject_point(cam_name, (xy[0], xy[1], 0.0))
                    if np.isfinite([u, v]).all() and 0 <= u < 3840 and 0 <= v < 2160:
                        pt = (round(u / 4), round(v / 4))
                        col = _color_for_gid(gid) if accepted else (60, 190, 255)
                        cv2.circle(panel, pt, 4, (0, 0, 0), -1, cv2.LINE_AA)
                        cv2.circle(panel, pt, 2, col, -1, cv2.LINE_AA)

                if ball_xyz is not None:
                    bx, by, bz = ball_xyz[:3]
                    uv = geometry.reproject_point(cam_name, (bx, by, bz / geometry.z_height_sign))
                    if np.isfinite(uv).all() and 0 <= uv[0] < 3840 and 0 <= uv[1] < 2160:
                        bpt = (round(uv[0] / 4), round(uv[1] / 4))
                        ball_trail_2d[cam_name].append(bpt)
                        pts = list(ball_trail_2d[cam_name])
                        for k in range(1, len(pts)):
                            cv2.line(panel, pts[k - 1], pts[k], (65, 255, 85), 2, cv2.LINE_AA)
                        cv2.circle(panel, bpt, 10, (65, 255, 85), 2, cv2.LINE_AA)
                        cv2.circle(panel, bpt, 3, (255, 255, 255), -1, cv2.LINE_AA)

                cv2.rectangle(panel, (6, 6), (275, 32), (18, 28, 28), -1)
                cv2.putText(
                    panel, f"{cam_name.upper()} | t={1800.0 + ts:.2f}s | {len(p_steps)} players",
                    (12, 24), 0, 0.48, (235, 245, 235), 1, cv2.LINE_AA,
                )
                panels.append(panel)

            lower = np.full((600, 1920, 3), bg_color, dtype=np.uint8)
            lower[:, 480:1440] = scene_bg

            for gid, accepted, xy in p_steps:
                base = project_3d(xy[0], xy[1], 0.0)
                head = project_3d(xy[0], xy[1], 0.9)
                col = _color_for_gid(gid) if accepted else (60, 190, 255)
                cv2.circle(lower, base, 5, (15, 25, 25), -1, cv2.LINE_AA)
                cv2.circle(lower, base, 4, col, -1, cv2.LINE_AA)
                cv2.line(lower, base, head, col, 1, cv2.LINE_AA)
                cv2.putText(lower, f"G{gid}", (head[0] + 3, head[1]), 0, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(lower, f"G{gid}", (head[0] + 3, head[1]), 0, 0.42, col, 1, cv2.LINE_AA)

            if ball_xyz is not None:
                bx, by, bz = float(ball_xyz[0]), float(ball_xyz[1]), max(0.0, float(ball_xyz[2]))
                b3 = project_3d(bx, by, bz)
                b_gnd = project_3d(bx, by, 0.0)
                ball_trail_3d.append(b3)
                pts3 = list(ball_trail_3d)
                for k in range(1, len(pts3)):
                    cv2.line(lower, pts3[k - 1], pts3[k], (65, 255, 85), 2, cv2.LINE_AA)
                cv2.line(lower, b_gnd, b3, (0, 235, 255), 1, cv2.LINE_AA)
                cv2.circle(lower, b_gnd, 3, (0, 235, 255), -1, cv2.LINE_AA)
                cv2.circle(lower, b3, 7, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(lower, b3, 6, (65, 255, 85), -1, cv2.LINE_AA)
                ball_hud = f"Ball: X={bx:.2f}  Y={by:.2f}  Z={bz:.2f} m"
            else:
                ball_hud = "Ball: --"

            cv2.putText(lower, f"Unified 3D Tracking (2 min)  |  t={1800.0 + ts:.2f}s", (24, 38),
                        0, 0.68, (230, 245, 235), 2, cv2.LINE_AA)
            cv2.putText(lower, f"Players: {len(p_steps)}", (24, 72),
                        0, 0.62, (160, 235, 190), 1, cv2.LINE_AA)
            cv2.putText(lower, ball_hud, (1470, 48),
                        0, 0.62, (65, 255, 85), 2, cv2.LINE_AA)
            cv2.putText(lower, "Unified G<id>: Players  |  Green: 3D Ball + Trail", (24, 576),
                        0, 0.50, (210, 225, 220), 1, cv2.LINE_AA)

            canvas = np.vstack((np.hstack(panels), lower))
            enc.stdin.write(canvas.tobytes())
            if (frame_idx + 1) % 500 == 0:
                print(f"Render progress: {frame_idx+1}/{actual_pairs}", flush=True)
    finally:
        enc.stdin.close()
        assert enc.wait() == 0
        del dec
        for f in files:
            f.close()

    render_s = time.perf_counter() - t_render0
    video_size_mb = round(video_path.stat().st_size / 2**20, 2)
    OUT_VOL.commit()

    return dict(
        gpu=torch.cuda.get_device_name(),
        clip="1800s-1920s (2 min)",
        n_pairs=actual_pairs,
        wall_s=round(wall_s, 3),
        end_to_end_pair_fps=round(actual_pairs / wall_s, 1),
        gpu_total_s=round(gpu_total_s, 3),
        gpu_only_pair_fps=round(actual_pairs / gpu_total_s, 1),
        decode_s=round(t_decode, 3),
        prepare_s=round(t_prep, 3),
        infer_s=round(t_infer, 3),
        collect_s=round(t_collect, 3),
        ball_s=round(ball_s, 3),
        player_worker_s=round(player_worker_s, 3),
        views_s=round(views_s, 3),
        peak_torch_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        player_identities=len({gid for gid, _ in compact_tracks}),
        player_segments=len(compact_tracks),
        player_frames=player_frames,
        frames_over_14=sum(c > 14 for c in counts.values()),
        max_players=max(counts.values(), default=0),
        ball_tracked_frames=ball_valid,
        ball_tracked_pct=round(100.0 * ball_valid / max(actual_pairs, 1), 1),
        ball_offline_frames=ball_offline,
        render_video_s=round(render_s, 2),
        video_size_mb=video_size_mb,
    )


@app.local_entrypoint()
def main():
    data = run.remote(3000)
    out = ROOT / "outputs/modal_a100_unified_2min"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    video_out = out / "unified_2min.mp4"
    with video_out.open("wb") as f:
        for chunk in OUT_VOL.read_file("unified_2min.mp4"):
            f.write(chunk)
    print(json.dumps(data, indent=2))
    print("Saved 2-min video ->", video_out)
