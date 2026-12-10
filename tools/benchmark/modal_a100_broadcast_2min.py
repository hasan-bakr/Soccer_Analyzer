"""2-minute (3,000 stereo 4K pairs) full Faz 1 + Faz 2 Broadcast AR & 2x2 Live Stats pipeline on Modal A100.

Stages:
1. Single-pass NVDEC + static FP16 TensorRT small.engine + OS-process Track-in-3D
2. 4-core Ball IMM-UKF + ORU-3D
3. Progressive 3-round Qwen2.5-VL-3B-Instruct (gloves + jersey # + bib color) + SigLIP Re-ID + Teams/GK
4. 3D Events (touch, pass, turnover, shot km/h, 3D goal) + FIFA SAOT Offside + Live Metrics
5. 2x2 Pro Broadcast Quad HD Video (CAM1 AR | CAM2 AR / 3D Tactical | Live Stats Panel) + VAR Freeze
"""

from collections import defaultdict, deque
import json
import math
from pathlib import Path
import pickle
import sys

import modal

ROOT = Path("/bench") if Path("/bench").exists() else Path(__file__).resolve().parents[2]
OUT_VOL = modal.Volume.from_name("soccer-unified-2min-out", create_if_missing=True)
HF_VOL = modal.Volume.from_name("soccer-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "fonts-dejavu-core", "fonts-urw-base35")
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
        "transformers>=4.49.0",
        "accelerate",
        "sentencepiece",
        "protobuf",
        "pillow",
    )
    .env({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HOME": "/cache/hf",
    })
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
            ROOT / "assets/calibration/adjusted/cameras.json",
            "/bench/assets/cameras.json",
        )
        .add_local_file(
            ROOT / "assets/scenes/futsal_final_v1/scene.json",
            "/bench/assets/scene.json",
        )
        .add_local_dir(ROOT / "src/soccer_analyzer", "/bench/src/soccer_analyzer")
    )

app = modal.App("soccer-broadcast-2min-a100")


def _player_worker(cal_path_str: str, in_q, out_q):
    """Separate OS process for Player Track-in-3D preserving full [x, y, vx, vy] state."""
    import time

    sys.path.insert(0, "/bench/src")
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.player_tracking.multiview import views_from_raw_boxes
    from soccer_analyzer.player_tracking.tracker_3d import track_3d
    from soccer_analyzer.unified import DEFAULT_PLAYER_CONFIG

    geometry = CameraGeometry.load(cal_path_str)
    t_start = None

    def tick_stream():
        nonlocal t_start
        while True:
            item = in_q.get()
            if item is None:
                break
            if t_start is None:
                t_start = time.perf_counter()
            frame_idx, ts, b1, s1, e1, b2, s2, e2 = item
            v1 = views_from_raw_boxes("cam1", ts, b1, scores=s1, embeddings=e1, min_score=0.22)
            v2 = views_from_raw_boxes("cam2", ts, b2, scores=s2, embeddings=e2, min_score=0.22)
            yield (v1, v2)

    try:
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
        compact_tracks = {}
        for key, hist in tracks.items():
            gid = int(key[0]) if isinstance(key, tuple) else int(key)
            rows = [
                [
                    float(s.frame_index),
                    float(s.timestamp_s),
                    float(s.state[0]),
                    float(s.state[1]),
                    float(s.state[2]),
                    float(s.state[3]),
                ]
                for s in hist
            ]
            if gid in compact_tracks:
                compact_tracks[gid].extend(rows)
                compact_tracks[gid].sort(key=lambda r: r[0])
            else:
                compact_tracks[gid] = rows
        out_q.put(("ok", compact_tracks, elapsed_s))
    except Exception as exc:
        import traceback
        out_q.put(("err", traceback.format_exc(), str(exc)))


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=24576,
    timeout=2400,
    volumes={"/out": OUT_VOL, "/cache/hf": HF_VOL},
)
def run(n_pairs: int = 3000, reuse_tracking_cache: bool = False, skip_video_render: bool = False):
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
    from soccer_analyzer.analytics import (
        ProgressiveIdentityResolver,
        QwenIdentityBackend,
        SiglipTorsoEmbedder,
        classify_teams,
        compute_match_metrics,
        detect_events,
        detect_offside_checks,
        merge_fragmented_tracks,
    )
    from soccer_analyzer.ar import (
        BoardAnimationState,
        FlameParticleSystem,
        compose_broadcast_quad,
        draw_broadcast_ar_camera,
        draw_tactical_3d_panel,
        render_stats_panel,
    )
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.match_pipeline import (
        BallFrame,
        CropObservation,
        MatchBundle,
        PlayerTrack,
        box_iou,
        crop_sharpness_score,
        extract_padded_player_crop,
        load_pitch_geometry,
        select_stratified_crops,
    )
    from soccer_analyzer.unified import (
        _apply_monocular_shot_recovery,
        ball_row_to_frame,
        load_wall_bounds,
        track_ball_offline,
    )

    LOGGER.setLevel(logging.ERROR)
    torch.set_num_threads(2)

    cal_path = Path("/bench/assets/cameras.json")
    scene_path = Path("/bench/assets/scene.json")
    geometry = CameraGeometry.load(cal_path)
    pitch = load_pitch_geometry(scene_path)
    wall_bounds = load_wall_bounds(scene_path)
    fps_video = 25.0

    cache_file = Path("/out/tracking_cache_2min.pkl")
    timings: dict[str, float] = {}
    t_total0 = time.perf_counter()

    if reuse_tracking_cache and cache_file.exists():
        cached = pickle.loads(cache_file.read_bytes())
        compact_tracks = cached["compact_tracks"]
        ball_merged = cached["ball_merged"]
        ball_rows = cached.get("ball_rows") or ball_merged
        raw_player_boxes = cached["raw_player_boxes"]
        actual_pairs = cached["actual_pairs"]
        mono_rec = _apply_monocular_shot_recovery(geometry, ball_merged, ball_rows, wall_bounds[0], wall_bounds[1])
        print(f"[cache] monocular_shot_recovery patched {mono_rec} coasting/gap frames", flush=True)
        timings["tracking_cache_load_s"] = round(time.perf_counter() - t_total0, 2)
    else:
        # ---- Stage 1: NVDEC + TensorRT + GPU-Resident SigLIP ReID + OS-Process 3D BoT-SORT ----
        from torchvision.ops import roi_align
        from transformers import SiglipVisionModel

        model = YOLO("/bench/assets/small.engine", task="detect")
        opt = dict(
            imgsz=[1728, 3072], device=0, half=True,
            conf=0.22, classes=[0, 1], verbose=False, end2end=False,
        )
        model.predict(torch.zeros((1, 3, 1728, 3072), device="cuda"), **opt)

        # Load SigLIP vision tower (already cached in /cache/hf) in FP16 for general-purpose
        # full-player ReID embeddings directly from NVDEC GPU tensors (handles striped jerseys,
        # shadows, viewpoints, and shorts with zero pixel-ratio heuristics!).
        reid_vision = SiglipVisionModel.from_pretrained(
            "google/siglip-base-patch16-224", torch_dtype=torch.float16
        ).to("cuda").eval()
        torch.cuda.synchronize()

        def _extract_gpu_reid(frame_chw_u8: torch.Tensor, boxes_np: np.ndarray) -> np.ndarray | None:
            if len(boxes_np) == 0:
                return None
            rois = torch.zeros((len(boxes_np), 5), device="cuda", dtype=torch.float32)
            rois[:, 1:] = torch.from_numpy(boxes_np).to("cuda", dtype=torch.float32)
            with torch.inference_mode():
                crops = roi_align(
                    frame_chw_u8.unsqueeze(0).float(), rois,
                    output_size=(224, 224), spatial_scale=1.0, aligned=True,
                )
                crops = (crops * (1.0 / 255.0) - 0.5) * 2.0
                feats = reid_vision(pixel_values=crops.half()).pooler_output
                feats = torch.nn.functional.normalize(feats.float(), dim=-1)
                return feats.cpu().numpy()

        def _has_close_players(boxes_np: np.ndarray) -> bool:
            """Return True if any two player bounding boxes overlap (actual crossing/occlusion)."""
            n = len(boxes_np)
            if n < 2:
                return False
            x1 = np.maximum(boxes_np[:, 0:1], boxes_np[None, :, 0])
            y1 = np.maximum(boxes_np[:, 1:2], boxes_np[None, :, 1])
            x2 = np.minimum(boxes_np[:, 2:3], boxes_np[None, :, 2])
            y2 = np.minimum(boxes_np[:, 3:4], boxes_np[None, :, 3])
            inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
            np.fill_diagonal(inter, 0.0)
            return bool(np.max(inter) > 0.0)

        sx, sy = 3840.0 / 3072.0, 2160.0 / 1728.0
        ctx = mp.get_context("spawn")
        in_q = ctx.Queue(maxsize=64)
        out_q = ctx.Queue()
        worker = ctx.Process(target=_player_worker, args=(str(cal_path), in_q, out_q))
        worker.start()

        files = [open(f"/bench/clip/cam{i}.mp4", "rb") for i in (1, 2)]
        dec = [
            nvc.CreateSimpleDecoder(f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP)
            for f in files
        ]

        t_gpu0 = time.perf_counter()
        ball_rows = []
        raw_player_boxes: dict[int, dict[str, np.ndarray]] = {}
        actual_pairs = 0
        reid_frames_run = 0

        for frame_idx in range(n_pairs):
            ts = frame_idx / fps_video
            b_imgs = [d.get_batch_frames(1) for d in dec]
            if any(len(b) == 0 for b in b_imgs):
                break
            actual_pairs += 1
            pair_dets = []
            raw_gpu_frames = []
            for im in (b_imgs[0][0], b_imgs[1][0]):
                x_raw = torch.from_dlpack(im)
                raw_gpu_frames.append(x_raw)
                x = (
                    interpolate(x_raw.unsqueeze(0).float(), size=(1728, 3072), mode="bilinear", align_corners=False)
                    .round_().mul_(1.0 / 255.0).contiguous()
                )
                out = model.predict(x, **opt)
                data = out[0].boxes.data.cpu().numpy()
                if len(data):
                    data[:, [0, 2]] *= sx
                    data[:, [1, 3]] *= sy
                pair_dets.append(data)

            obs = []
            p_pair = []
            for cam_name, data, x_raw in zip(("cam1", "cam2"), pair_dets, raw_gpu_frames):
                if len(data):
                    cls = data[:, 5]
                    bmask = (cls == 0) & (data[:, 4] >= 0.50)
                    if bmask.any():
                        balls = data[bmask]
                        x1, y1, x2, y2, conf, _ = balls[int(np.argmax(balls[:, 4]))]
                        obs.append({
                            "camera_id": cam_name,
                            "pixel_xy": [float((x1 + x2) * 0.5), float((y1 + y2) * 0.5)],
                            "confidence": float(conf),
                        })
                    pmask = cls == 1
                    p_boxes = data[pmask, :4].copy() if pmask.any() else np.zeros((0, 4), dtype=np.float32)
                    p_scores = data[pmask, 4].copy() if pmask.any() else np.zeros((0,), dtype=np.float32)
                else:
                    p_boxes = np.zeros((0, 4), dtype=np.float32)
                    p_scores = np.zeros((0,), dtype=np.float32)
                p_embs = None
                if len(p_boxes) and (frame_idx % 5 == 0 or _has_close_players(p_boxes)):
                    p_embs = _extract_gpu_reid(x_raw, p_boxes)
                    reid_frames_run += 1
                p_pair.append((p_boxes, p_scores, p_embs))

            if frame_idx % 10 == 0:
                raw_player_boxes[frame_idx] = {"cam1": p_pair[0][0], "cam2": p_pair[1][0]}

            row = {"timestamp_s": ts, "observations": obs}
            if len(obs) == 2:
                a, b = obs[0]["pixel_xy"], obs[1]["pixel_xy"]
                xyz = geometry.triangulate_ball_point(a, b)
                if xyz is not None and geometry.triangulation_reprojection_error(a, b, xyz)["max"] < 100.0:
                    row["stereo_seed"] = [float(xyz[0]), float(xyz[1]), max(0.0, float(xyz[2] * geometry.z_height_sign))]
            ball_rows.append(row)
            in_q.put((frame_idx, ts, p_pair[0][0], p_pair[0][1], p_pair[0][2], p_pair[1][0], p_pair[1][1], p_pair[1][2]))

        in_q.put(None)
        for f in files:
            f.close()
        del dec, model, reid_vision
        torch.cuda.empty_cache()
        timings["gpu_s"] = round(time.perf_counter() - t_gpu0, 2)
        timings["reid_cam_frames"] = reid_frames_run

        status, payload, player_s = out_q.get()
        worker.join()
        if status != "ok":
            raise RuntimeError(f"Player worker failed:\n{payload}")
        compact_tracks = payload
        timings["player_s"] = round(player_s, 2)

        # ---- Stage 2: 4-Core Ball IMM-UKF + ORU-3D ----
        player_pos_by_frame: dict[int, list[tuple[float, float]]] = {}
        for hist in compact_tracks.values():
            for row in hist:
                player_pos_by_frame.setdefault(int(row[0]), []).append((float(row[2]), float(row[3])))

        t_ball0 = time.perf_counter()
        ball_merged = track_ball_offline(
            geometry,
            ball_rows,
            player_positions_by_frame=player_pos_by_frame,
            wall_bounds_xy=wall_bounds,
            measurement_selection=True,
            local_recovery=True,
            max_workers=4,
        )
        timings["ball_s"] = round(time.perf_counter() - t_ball0, 2)

        cache_file.write_bytes(pickle.dumps({
            "compact_tracks": compact_tracks,
            "ball_merged": ball_merged,
            "ball_rows": ball_rows,
            "raw_player_boxes": raw_player_boxes,
            "actual_pairs": actual_pairs,
        }))
        OUT_VOL.commit()

    # Build canonical BallFrame and PlayerTrack objects (both offline AND online xyz_m states!)
    ball_frames: list[BallFrame] = [
        BallFrame(**ball_row_to_frame(fidx, row))
        for fidx, row in enumerate(ball_merged)
    ]

    players: dict[int, PlayerTrack] = {
        gid: PlayerTrack(global_id=gid, frames=hist)
        for gid, hist in compact_tracks.items()
        if len(hist) >= 15
    }

    # ---- Stage 3: Progressive 3-Round Qwen2.5-VL-3B + SigLIP Identity ----
    t_id0 = time.perf_counter()
    obs_by_track: dict[int, list[CropObservation]] = defaultdict(list)
    lg_x, lg_y = pitch.left_goal.x_mean, pitch.left_goal.y_center
    rg_x, rg_y = pitch.right_goal.x_mean, pitch.right_goal.y_center

    for gid, tr in players.items():
        for row in tr.frames:
            fidx = int(row[0])
            if fidx not in raw_player_boxes:
                continue
            ts = float(row[1])
            px, py = float(row[2]), float(row[3])
            # Distance from ball to the goal closest to this player
            bf = ball_frames[fidx] if fidx < len(ball_frames) else None
            b2g = None
            if bf is not None and bf.tracked:
                gx, gy = (lg_x, lg_y) if abs(px - lg_x) <= abs(px - rg_x) else (rg_x, rg_y)
                b2g = math.hypot(float(bf.x) - gx, float(bf.y) - gy)

            best_obs: CropObservation | None = None
            for cam_name in ("cam1", "cam2"):
                boxes = raw_player_boxes[fidx][cam_name]
                if len(boxes) == 0:
                    continue
                uv = geometry.reproject_point(cam_name, np.array([px, py, 0.0]))
                if uv is None or not np.all(np.isfinite(uv)):
                    continue
                # Match projected ground foot to nearest bottom-center of a raw bbox
                foot_u = 0.5 * (boxes[:, 0] + boxes[:, 2])
                foot_v = boxes[:, 3]
                dists = np.hypot(foot_u - uv[0], foot_v - uv[1])
                bi = int(np.argmin(dists))
                if dists[bi] > 90.0:
                    continue
                b = tuple(float(v) for v in boxes[bi])
                bh = b[3] - b[1]
                if bh < 75.0:
                    continue
                max_iou = max(
                    (box_iou(b, tuple(float(v) for v in boxes[j])) for j in range(len(boxes)) if j != bi),
                    default=0.0,
                )
                cand = CropObservation(
                    frame_idx=fidx, timestamp_s=ts, camera_id=cam_name,
                    box_xyxy=b, box_height_px=bh, sharpness=100.0,
                    max_other_iou=max_iou, ball_to_goal_m=b2g,
                )
                if best_obs is None or cand.quality > best_obs.quality:
                    best_obs = cand
            if best_obs is not None:
                obs_by_track[gid].append(best_obs)

    # Pre-extract 24 well-spaced full + tight-torso crops + CIE-LAB per player in 1 fast NVDEC pass!
    from soccer_analyzer.analytics.teams import discover_dominant_team_colors, split_team_swaps
    from soccer_analyzer.match_pipeline import AppearanceSample, extract_torso_lab

    selected_obs_by_track: dict[int, list[CropObservation]] = {}
    needed_frames: dict[str, set[int]] = {"cam1": set(), "cam2": set()}
    obs_by_cam_frame: dict[tuple[str, int], list[tuple[int, CropObservation]]] = defaultdict(list)
    for gid in players:
        sel = select_stratified_crops(obs_by_track.get(gid, []), num_crops=24, min_frame_gap=10)
        if sel:
            selected_obs_by_track[gid] = sel
            for o in sel:
                needed_frames[o.camera_id].add(o.frame_idx)
                obs_by_cam_frame[(o.camera_id, o.frame_idx)].append((gid, o))

    padded_crop_map: dict[tuple, np.ndarray] = {}
    torso_crops_with_frames: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for cam_name in ("cam1", "cam2"):
        want = needed_frames[cam_name]
        if not want:
            continue
        max_f = max(want)
        fobj = open(f"/bench/clip/{cam_name}.mp4", "rb")
        dec_c = nvc.CreateSimpleDecoder(fobj, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP)
        for fidx in range(max_f + 1):
            b_imgs = dec_c.get_batch_frames(1)
            if not b_imgs:
                break
            if fidx not in want:
                continue
            t_rgb = torch.from_dlpack(b_imgs[0])
            img = np.ascontiguousarray(t_rgb.permute(1, 2, 0).flip(-1).cpu().numpy())
            H_i, W_i = img.shape[:2]
            for gid, o in obs_by_cam_frame[(cam_name, fidx)]:
                pcrop = extract_padded_player_crop(img, o.box_xyxy)
                if pcrop is not None:
                    padded_crop_map[(cam_name, fidx, o.box_xyxy)] = pcrop
                # Only feed unoccluded torso crops (max_other_iou <= 0.10) to SigLIP swap splitter
                # so close player crossings (e.g. 0.5m apart at F2093) never trigger false team splits!
                if o.max_other_iou <= 0.10:
                    x1, y1, x2, y2 = o.box_xyxy
                    bw, bh = x2 - x1, y2 - y1
                    tx1, tx2 = max(0, int(round(x1 + 0.22 * bw))), min(W_i, int(round(x1 + 0.78 * bw)))
                    ty1, ty2 = max(0, int(round(y1 + 0.18 * bh))), min(H_i, int(round(y1 + 0.50 * bh)))
                    if tx2 - tx1 >= 10 and ty2 - ty1 >= 10:
                        torso_crops_with_frames[gid].append((fidx, img[ty1:ty2, tx1:tx2].copy()))
                    lab_res = extract_torso_lab(img, o.box_xyxy)
                    if lab_res is not None:
                        players[gid].appearance_samples.append(
                            AppearanceSample(fidx, o.timestamp_s, cam_name, lab_res[0], lab_res[1])
                        )
        fobj.close()
        del dec_c

    def _load_crop(obs: CropObservation):
        return padded_crop_map.get((obs.camera_id, obs.frame_idx, obs.box_xyxy))

    # Step 3a: Quick color discovery from 4 longest tracks via Qwen, then SigLIP per-crop scoring
    # + automatic Track-in-3D ID-swap splitting BEFORE full Qwen identity resolution!
    qwen_backend = QwenIdentityBackend("Qwen/Qwen2.5-VL-3B-Instruct")
    longest_ids = [gid for gid, _ in sorted(players.items(), key=lambda kv: -len(kv[1].frames))[:6]]
    seed_colors = []
    for gid in longest_ids:
        sel4 = select_stratified_crops(selected_obs_by_track.get(gid, []), num_crops=4, min_frame_gap=20)
        crops4 = [c for c in (_load_crop(o) for o in sel4) if c is not None]
        if crops4:
            ans = qwen_backend.query_player(gid, crops4)
            if ans.bib_color:
                players[gid].bib_color = ans.bib_color
                seed_colors.append(ans.bib_color)
    dom_colors = discover_dominant_team_colors(players) or ("blue", "red")

    t_sig0 = time.perf_counter()
    siglip = SiglipTorsoEmbedder("google/siglip-base-patch16-224", device="cuda")
    per_crop_scores, _ = siglip.score_crops_zero_shot(torso_crops_with_frames, dom_colors[0], dom_colors[1])
    del siglip
    torch.cuda.empty_cache()
    timings["siglip_s"] = round(time.perf_counter() - t_sig0, 2)

    n_before_split = len(players)
    players, siglip_zs_probs = split_team_swaps(players, per_crop_scores, min_segment_frames=20)
    print(f"[swap_split] tracks {n_before_split} -> {len(players)} pure single-team sub-tracks", flush=True)

    # Re-index selected observations onto the pure (un-swapped) sub-tracks by frame range
    sub_obs_by_track: dict[int, list[CropObservation]] = defaultdict(list)
    all_obs_flat = [o for lst in selected_obs_by_track.values() for o in lst]
    for gid, tr in players.items():
        f_lo, f_hi = tr.start_frame, tr.end_frame
        tr_frames_xy = {int(r[0]): (float(r[2]), float(r[3])) for r in tr.frames}
        for o in all_obs_flat:
            if not (f_lo <= o.frame_idx <= f_hi) or o.frame_idx not in tr_frames_xy:
                continue
            px, py = tr_frames_xy[o.frame_idx]
            uv = geometry.reproject_point(o.camera_id, np.array([px, py, 0.0]))
            if uv is None or not np.all(np.isfinite(uv)):
                continue
            fu = 0.5 * (o.box_xyxy[0] + o.box_xyxy[2])
            fv = o.box_xyxy[3]
            if math.hypot(fu - uv[0], fv - uv[1]) <= 90.0:
                sub_obs_by_track[gid].append(o)

    # Step 3b: Progressive 3-round Qwen2.5-VL-3B on pure single-team sub-tracks!
    resolver = ProgressiveIdentityResolver(
        qwen_backend, max_rounds=3, crops_per_round=4, min_frame_gap=15, gk_candidates_per_side=3
    )
    id_audit = resolver.resolve(players, sub_obs_by_track, _load_crop, pitch)
    del qwen_backend
    torch.cuda.empty_cache()
    HF_VOL.commit()
    timings["qwen_identity_s"] = round(time.perf_counter() - t_id0 - timings["siglip_s"], 2)

    team_info = classify_teams(players, pitch, siglip_zs_probs=siglip_zs_probs)
    players = merge_fragmented_tracks(players)
    team_info = classify_teams(players, pitch, siglip_zs_probs=siglip_zs_probs)
    attack_dirs = team_info.get("attack_directions", {"team_a": 1, "team_b": -1})

    team_a_name = team_info.get("team_colors", {}).get("team_a", "blue").upper()
    team_b_name = team_info.get("team_colors", {}).get("team_b", "red").upper()

    # ---- Stage 4: 3D Events + FIFA SAOT Offside + Live Time-Series Metrics ----
    t_ev0 = time.perf_counter()
    events = detect_events(ball_frames, players, pitch, attack_dirs=attack_dirs)
    offside_checks = detect_offside_checks(events, ball_frames, players, pitch, attack_dirs=attack_dirs)
    bundle = MatchBundle(
        metadata={
            "match_id": "2min_broadcast_demo",
            "fps": fps_video,
            "n_frames": actual_pairs,
            "team_names": {"team_a": team_a_name, "team_b": team_b_name},
            "team_info": team_info,
            "vlm_audit": {
                "rounds_run": id_audit.rounds_run,
                "total_queries": id_audit.total_queries,
                "queries_per_round": id_audit.queries_per_round,
            },
        },
        players=players,
        ball=ball_frames,
        events=events,
        offside_checks=offside_checks,
    )
    metrics = compute_match_metrics(bundle, pitch, attack_dirs=attack_dirs)
    bundle.analytics = {
        "attack_directions": metrics["attack_directions"],
        "summary": metrics["summary"],
        "player_stats": metrics["player_stats"],
        "pass_network": metrics["pass_network"],
        "shot_map": metrics["shot_map"],
    }
    bundle.save("/out/broadcast_match_data.json")
    timings["analytics_s"] = round(time.perf_counter() - t_ev0, 2)

    # ---- Stage 5: Render 2x2 Pro Broadcast Quad HD Video (1920x1080 @ 25fps) ----
    t_ren0 = time.perf_counter()
    players_by_frame: dict[int, list[dict]] = defaultdict(list)
    for gid, tr in players.items():
        for row in tr.frames:
            fidx = int(row[0])
            spd = math.hypot(float(row[4]), float(row[5])) * 3.6
            players_by_frame[fidx].append({
                "player_id": gid,
                "team_id": tr.team_id,
                "is_goalkeeper": tr.is_goalkeeper,
                "label": tr.label,
                "jersey_number": tr.jersey_number,
                "x": float(row[2]),
                "y": float(row[3]),
                "vx": float(row[4]),
                "vy": float(row[5]),
                "speed_kmh": spd,
            })

    # Map VAR offside checks to frames (freeze up to 3 offside calls for 2.0s = 50 frames)
    offside_by_frame: dict[int, any] = {}
    freeze_frames: set[int] = set()
    offside_count = 0
    for chk in offside_checks:
        if chk.is_offside and offside_count < 3:
            offside_by_frame[chk.frame_idx] = chk
            freeze_frames.add(chk.frame_idx)
            offside_count += 1

    # Recent pass segments by frame for 3D tactical view (only show passes from last 5 seconds)
    pass_events = [e for e in events if e.event_type == "pass" and e.start_xyz and e.end_xyz]
    pass_ptr = 0
    recent_passes: list[tuple[int, tuple[float, float], tuple[float, float], str]] = []

    out_mp4 = "/out/broadcast_2min.mp4"
    if not skip_video_render:
        ff = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", "1920x1080", "-r", "25", "-i", "-",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                out_mp4,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Decode both 4K videos via NVDEC GPU + GPU resize to 960x540 (6x faster than CPU VideoCapture!)
        ren_files = [open(f"/bench/clip/cam{i}.mp4", "rb") for i in (1, 2)]
        ren_dec = [
            nvc.CreateSimpleDecoder(f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP)
            for f in ren_files
        ]
        ball_trail: deque[tuple[float, float, float]] = deque(maxlen=18)
        frame_stats = metrics["frame_stats"]
        shot_events = [e for e in events if e.event_type == "shot"]
        shot_by_frame = {e.frame_idx: e for e in shot_events}
        goal_events = [e for e in events if e.event_type == "goal"]
        goal_by_frame = {e.frame_idx: e for e in goal_events}

        def _shot_details(se) -> dict:
            tname = team_a_name if se.team_id == "team_a" else team_b_name
            plbl = players[se.player_id].label if se.player_id in players else ""
            return {
                "team_id": se.team_id,
                "team_name": tname,
                "shooter_label": plbl,
                "callout_label": f"{tname.title()} {plbl}".strip(),
                "speed_kmh": se.speed_kmh,
                "distance_m": se.distance_m,
                "outcome": se.outcome,
            }

        def _goal_details(ge) -> dict:
            tname = team_a_name if ge.team_id == "team_a" else team_b_name
            plbl = players[ge.player_id].label if ge.player_id in players else ""
            hit = ge.end_xyz or ge.start_xyz or (pitch.right_goal.x_mean, 11.0, 0.5)
            return {
                "team_id": ge.team_id,
                "team_name": tname,
                "scorer_label": plbl,
                "speed_kmh": ge.speed_kmh,
                "hit_xyz": hit,
                "goal_side": ge.metadata.get("goal_side", "right"),
            }

        flames_c1 = FlameParticleSystem(seed=11)
        flames_c2 = FlameParticleSystem(seed=22)
        anim = BoardAnimationState(fps=fps_video)

        for fidx in range(actual_pairs):
            b_imgs = [d.get_batch_frames(1) for d in ren_dec]
            if any(len(b) == 0 for b in b_imgs):
                break

            # GPU resize 4K RGBP -> 960x540 BGR uint8
            pair_bgr = []
            for im in (b_imgs[0][0], b_imgs[1][0]):
                t_rgb = torch.from_dlpack(im).unsqueeze(0).float()
                t_small = interpolate(t_rgb, size=(540, 960), mode="bilinear", align_corners=False)[0]
                arr_bgr = t_small.clamp_(0, 255).byte().permute(1, 2, 0).flip(-1).cpu().numpy()
                pair_bgr.append(np.ascontiguousarray(arr_bgr))
            im1_s, im2_s = pair_bgr[0], pair_bgr[1]

            bf = ball_frames[fidx]
            ts = bf.timestamp_s
            b_xyz = (float(bf.x), float(bf.y), float(bf.z)) if bf.tracked else None
            if b_xyz is not None:
                ball_trail.append(b_xyz)
            elif len(ball_trail) > 0:
                ball_trail.popleft()

            while pass_ptr < len(pass_events) and pass_events[pass_ptr].frame_idx <= fidx:
                pe = pass_events[pass_ptr]
                recent_passes.append((pe.frame_idx, (pe.start_xyz[0], pe.start_xyz[1]), (pe.end_xyz[0], pe.end_xyz[1]), pe.team_id))
                pass_ptr += 1
            active_passes = [(s, e, t) for pf, s, e, t in recent_passes if fidx - pf <= 125][-4:]

            # Completed pass kinetic arcs (0.65s from receive timestamp)
            pass_arcs = []
            for pe in pass_events:
                rec_t = float(pe.metadata.get("receive_timestamp_s", pe.timestamp_s))
                age = ts - rec_t
                if 0.0 <= age <= 0.65:
                    pass_arcs.append({
                        "start_xy": (pe.start_xyz[0], pe.start_xyz[1]),
                        "end_xy": (pe.end_xyz[0], pe.end_xyz[1]),
                        "distance_m": pe.distance_m,
                        "team_id": pe.team_id,
                        "progress": age / 0.65,
                    })

            # 3-tier ball VFX hierarchy:
            # 1. Fast passes / crosses -> 0.0 (clean 3D trail only, no flame)
            # 2. Non-goal shots        -> 0.72 (controlled amber shot flame + optical radar callout)
            # 3. Goals                 -> 1.00 (full white-gold super-flame + 3D goal-plane CV flash)
            spd_kmh = bf.speed_mps * 3.6
            flame = 0.0
            for se in shot_events:
                if -0.08 <= (ts - se.timestamp_s) <= 1.10:
                    flame = max(flame, 1.0 if se.outcome == "goal" else 0.72)
            for ge in goal_events:
                if -0.40 <= (ts - ge.timestamp_s) <= 1.10:
                    flame = 1.0

            goal_flash = None
            for ge in goal_events:
                age = ts - ge.timestamp_s
                if 0.0 <= age <= 1.10:
                    goal_flash = {**_goal_details(ge), "progress": age / 1.10}
                    break

            shot_callout = None
            for se in shot_events:
                if se.outcome == "goal":
                    continue
                age = ts - se.timestamp_s
                if 0.04 <= age <= 1.25:
                    shot_callout = {**_shot_details(se), "progress": (age - 0.04) / 1.21}
                    break

            fstat = frame_stats.get(fidx, {})
            g_ev = _goal_details(goal_by_frame[fidx]) if fidx in goal_by_frame else None
            s_ev = _shot_details(shot_by_frame[fidx]) if fidx in shot_by_frame else None
            anim.step(fstat, goal_event=g_ev, shot_event=s_ev)

            p_frame = players_by_frame.get(fidx, [])
            ochk = offside_by_frame.get(fidx)

            ar1 = draw_broadcast_ar_camera(
                im1_s, geometry, "cam1", p_frame,
                ball_xyz=b_xyz, ball_speed_kmh=spd_kmh,
                ball_trail_xyz=list(ball_trail), passing_lanes=None,
                pitch_control=None, offside_check=ochk, pitch=pitch,
                coord_scale=0.25,
                flame_system=flames_c1, flame_intensity=flame,
                goal_flash=goal_flash, pass_arcs=pass_arcs,
                shot_callout=shot_callout,
            )
            ar2 = draw_broadcast_ar_camera(
                im2_s, geometry, "cam2", p_frame,
                ball_xyz=b_xyz, ball_speed_kmh=spd_kmh,
                ball_trail_xyz=list(ball_trail), passing_lanes=None,
                pitch_control=None, offside_check=ochk, pitch=pitch,
                coord_scale=0.25,
                flame_system=flames_c2, flame_intensity=flame,
                goal_flash=goal_flash, pass_arcs=pass_arcs,
                shot_callout=shot_callout,
            )
            tac = draw_tactical_3d_panel(
                pitch, p_frame, ball_xyz=b_xyz,
                ball_trail_xyz=list(ball_trail),
                recent_pass_segments=active_passes,
                flame_intensity=flame,
            )
            st = render_stats_panel(
                fstat,
                team_a_name=team_a_name,
                team_b_name=team_b_name,
                anim_state=anim,
            )
            quad = compose_broadcast_quad(ar1, ar2, tac, st, out_size=(1920, 1080))
            raw_bytes = quad.tobytes()
            ff.stdin.write(raw_bytes)
            if fidx in freeze_frames:
                for _ in range(49):
                    ff.stdin.write(raw_bytes)
            if (fidx + 1) % 500 == 0:
                print(f"[render] {fidx + 1}/{actual_pairs} frames ({time.perf_counter() - t_ren0:.1f}s)", flush=True)

        for f in ren_files:
            f.close()
        del ren_dec
        ff.stdin.close()
        ff.wait()
        timings["render_s"] = round(time.perf_counter() - t_ren0, 2)
    else:
        timings["render_s"] = 0.0
    timings["total_s"] = round(time.perf_counter() - t_total0, 2)

    summary = {
        "timings": timings,
        "team_names": {"team_a": team_a_name, "team_b": team_b_name},
        "vlm_audit": {
            "rounds_run": id_audit.rounds_run,
            "total_queries": id_audit.total_queries,
            "queries_per_round": id_audit.queries_per_round,
        },
        "players_resolved": [
            {
                "id": gid,
                "label": tr.label,
                "team": tr.team_id,
                "gk": tr.is_goalkeeper,
                "gloves": tr.glove_votes,
                "bib_color": tr.bib_color,
                "frames": len(tr.frames),
            }
            for gid, tr in sorted(players.items())
        ],
        "event_counts": {
            et: sum(1 for e in events if e.event_type == et)
            for et in ("touch", "pass", "turnover", "shot", "goal")
        },
        "offside_checks": len(offside_checks),
        "offsides_flagged": sum(1 for c in offside_checks if c.is_offside),
        "final_stats": metrics["summary"],
        "video_mb": round(Path(out_mp4).stat().st_size / (1024 * 1024), 2) if Path(out_mp4).exists() else 0.0,
    }
    Path("/out/broadcast_summary.json").write_text(json.dumps(summary, indent=2))
    OUT_VOL.commit()
    return summary


@app.local_entrypoint()
def main(n_pairs: int = 3000, reuse_cache: bool = False, skip_video_render: bool = False):
    out_dir = ROOT / "outputs/modal_a100_broadcast_2min"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = run.remote(
        n_pairs=n_pairs,
        reuse_tracking_cache=reuse_cache,
        skip_video_render=skip_video_render,
    )
    (out_dir / "broadcast_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== 2-MIN 2x2 BROADCAST AR SUMMARY ===")
    print(json.dumps(summary, indent=2))

    # Download match_data.json (and video if rendered) from Modal Volume
    to_dl = [("broadcast_match_data.json", "broadcast_match_data.json")]
    if not skip_video_render:
        to_dl.insert(0, ("broadcast_2min.mp4", "broadcast_2min.mp4"))
    for remote_name, local_name in to_dl:
        data = b"".join(OUT_VOL.read_file(remote_name))
        (out_dir / local_name).write_bytes(data)
        print(f"Downloaded {out_dir / local_name} ({len(data) / (1024 * 1024):.1f} MB)")
