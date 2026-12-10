"""Production multi-GPU 5-minute sharded full-match pipeline on Modal A100 (Map-Reduce).

Usage example (5-min parallel chunks on a full 60-min match):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tools/match/modal_match_runner.py \
        --match-id futsal_full_01 --cam1 /path/cam1.mp4 --cam2 /path/cam2.mp4 \
        --duration-s 3600 --chunk-s 300 --overlap-s 10

Usage example (2x60s overlap stitch test on the 2-min clip):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run tools/match/modal_match_runner.py \
        --match-id demo_2min_2gpu --cam1 outputs/modal_a100_unified_2min/inputs/cam1.mp4 \
        --cam2 outputs/modal_a100_unified_2min/inputs/cam2.mp4 \
        --duration-s 120 --chunk-s 60 --overlap-s 10
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import modal

ROOT = Path("/bench") if Path("/bench").exists() else Path(__file__).resolve().parents[2]
MATCH_VOL = modal.Volume.from_name("soccer-match-chunks", create_if_missing=True)
HF_VOL = modal.Volume.from_name("soccer-hf-cache", create_if_missing=True)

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

app = modal.App("soccer-match-sharded-a100")


def _player_worker(cal_path_str: str, in_q, out_q):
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
            frame_idx, ts, b1, s1, b2, s2 = item
            v1 = views_from_raw_boxes("cam1", ts, b1, scores=s1, min_score=0.22)
            v2 = views_from_raw_boxes("cam2", ts, b2, scores=s2, min_score=0.22)
            yield (v1, v2)

    try:
        tracks = track_3d(
            geometry, tick_stream(), DEFAULT_PLAYER_CONFIG,
            enable_top_fallback=True, audit=None, assignments={},
        )
        elapsed_s = time.perf_counter() - (t_start or time.perf_counter())
        compact = {}
        for key, hist in tracks.items():
            gid = int(key[0]) if isinstance(key, tuple) else int(key)
            rows = [
                [
                    float(s.frame_index), float(s.timestamp_s),
                    float(s.state[0]), float(s.state[1]),
                    float(s.state[2]), float(s.state[3]),
                ]
                for s in hist
            ]
            if gid in compact:
                compact[gid].extend(rows)
                compact[gid].sort(key=lambda r: r[0])
            else:
                compact[gid] = rows
        out_q.put(("ok", compact, elapsed_s))
    except Exception as exc:
        import traceback
        out_q.put(("err", traceback.format_exc(), str(exc)))


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=24576,
    timeout=2400,
    volumes={"/match": MATCH_VOL, "/cache/hf": HF_VOL},
)
def process_chunk(job: dict) -> dict:
    """Process one overlapped 5-minute stereo 4K chunk on a dedicated Modal A100 GPU."""
    import logging
    import multiprocessing as mp
    import time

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
        discover_dominant_team_colors,
        merge_fragmented_tracks,
        split_team_swaps,
    )
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.match_pipeline import (
        AppearanceSample,
        BallFrame,
        CropObservation,
        MatchBundle,
        PlayerTrack,
        box_iou,
        extract_padded_player_crop,
        extract_torso_lab,
        load_pitch_geometry,
        select_stratified_crops,
    )
    from soccer_analyzer.unified import ball_row_to_frame, load_wall_bounds, track_ball_offline

    LOGGER.setLevel(logging.ERROR)
    torch.set_num_threads(2)

    match_id = job["match_id"]
    chunk_id = int(job["chunk_id"])
    n_pairs = int(job["n_frames"])
    fps = float(job.get("fps", 25.0))
    force = bool(job.get("force", False))

    chunk_dir = Path(f"/match/{match_id}/chunk_{chunk_id:02d}")
    bundle_out = chunk_dir / "chunk_bundle.json"
    if bundle_out.exists() and not force:
        return {"chunk_id": chunk_id, "cached": True, "bundle_path": str(bundle_out)}

    t0 = time.perf_counter()
    cal_path = Path("/bench/assets/cameras.json")
    scene_path = Path("/bench/assets/scene.json")
    geometry = CameraGeometry.load(cal_path)
    pitch = load_pitch_geometry(scene_path)
    wall_bounds = load_wall_bounds(scene_path)

    # 1. NVDEC + static FP16 TensorRT small.engine + OS-process Track-in-3D
    model = YOLO("/bench/assets/small.engine", task="detect")
    opt = dict(imgsz=[1728, 3072], device=0, half=True, conf=0.22, classes=[0, 1], verbose=False, end2end=False)
    model.predict(torch.zeros((1, 3, 1728, 3072), device="cuda"), **opt)
    torch.cuda.synchronize()

    sx, sy = 3840.0 / 3072.0, 2160.0 / 1728.0
    ctx = mp.get_context("spawn")
    in_q, out_q = ctx.Queue(maxsize=64), ctx.Queue()
    worker = ctx.Process(target=_player_worker, args=(str(cal_path), in_q, out_q))
    worker.start()

    files = [open(chunk_dir / f"cam{i}.mp4", "rb") for i in (1, 2)]
    dec = [
        nvc.CreateSimpleDecoder(f, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP)
        for f in files
    ]
    ball_rows = []
    raw_player_boxes: dict[int, dict[str, np.ndarray]] = {}
    actual_pairs = 0

    for frame_idx in range(n_pairs):
        ts = frame_idx / fps
        b_imgs = [d.get_batch_frames(1) for d in dec]
        if any(len(b) == 0 for b in b_imgs):
            break
        actual_pairs += 1
        pair_dets = []
        for im in (b_imgs[0][0], b_imgs[1][0]):
            x = torch.from_dlpack(im)
            x = interpolate(x.unsqueeze(0).float(), size=(1728, 3072), mode="bilinear", align_corners=False).round_().mul_(1.0 / 255.0).contiguous()
            data = model.predict(x, **opt)[0].boxes.data.cpu().numpy()
            if len(data):
                data[:, [0, 2]] *= sx
                data[:, [1, 3]] *= sy
            pair_dets.append(data)

        obs, p_pair = [], []
        for cam_name, data in zip(("cam1", "cam2"), pair_dets):
            if len(data):
                cls = data[:, 5]
                bmask = (cls == 0) & (data[:, 4] >= 0.50)
                if bmask.any():
                    balls = data[bmask]
                    x1, y1, x2, y2, conf, _ = balls[int(np.argmax(balls[:, 4]))]
                    obs.append({"camera_id": cam_name, "pixel_xy": [float(0.5 * (x1 + x2)), float(0.5 * (y1 + y2))], "confidence": float(conf)})
                pmask = cls == 1
                p_boxes = data[pmask, :4].copy() if pmask.any() else np.zeros((0, 4), dtype=np.float32)
                p_scores = data[pmask, 4].copy() if pmask.any() else np.zeros((0,), dtype=np.float32)
            else:
                p_boxes = np.zeros((0, 4), dtype=np.float32)
                p_scores = np.zeros((0,), dtype=np.float32)
            p_pair.append((p_boxes, p_scores))

        if frame_idx % 10 == 0:
            raw_player_boxes[frame_idx] = {"cam1": p_pair[0][0], "cam2": p_pair[1][0]}

        row = {"timestamp_s": ts, "observations": obs}
        if len(obs) == 2:
            a, b = obs[0]["pixel_xy"], obs[1]["pixel_xy"]
            xyz = geometry.triangulate_ball_point(a, b)
            if xyz is not None and geometry.triangulation_reprojection_error(a, b, xyz)["max"] < 100.0:
                row["stereo_seed"] = [float(xyz[0]), float(xyz[1]), max(0.0, float(xyz[2] * geometry.z_height_sign))]
        ball_rows.append(row)
        in_q.put((frame_idx, ts, p_pair[0][0], p_pair[0][1], p_pair[1][0], p_pair[1][1]))

    in_q.put(None)
    for f in files:
        f.close()
    del dec, model
    torch.cuda.empty_cache()

    status, payload, player_s = out_q.get()
    worker.join()
    if status != "ok":
        raise RuntimeError(f"Chunk {chunk_id} player worker failed:\n{payload}")
    compact_tracks = payload

    # 2. 4-Core Ball IMM-UKF + ORU-3D + Monocular Shot Recovery
    player_pos_by_frame: dict[int, list[tuple[float, float]]] = {}
    for hist in compact_tracks.values():
        for row in hist:
            player_pos_by_frame.setdefault(int(row[0]), []).append((float(row[2]), float(row[3])))

    ball_merged = track_ball_offline(
        geometry, ball_rows,
        player_positions_by_frame=player_pos_by_frame,
        wall_bounds_xy=wall_bounds,
        measurement_selection=True,
        local_recovery=True,
        max_workers=4,
    )

    ball_frames: list[BallFrame] = [
        BallFrame(**ball_row_to_frame(fidx, row))
        for fidx, row in enumerate(ball_merged)
    ]

    players: dict[int, PlayerTrack] = {
        gid: PlayerTrack(global_id=gid, frames=hist)
        for gid, hist in compact_tracks.items()
        if len(hist) >= 15
    }

    # 3. Single-pass NVDEC crops + SigLIP swap splitter + 3-round Qwen2.5-VL-3B
    obs_by_track: dict[int, list[CropObservation]] = defaultdict(list)
    lg_x, lg_y = pitch.left_goal.x_mean, pitch.left_goal.y_center
    rg_x, rg_y = pitch.right_goal.x_mean, pitch.right_goal.y_center
    for gid, tr in players.items():
        for row in tr.frames:
            fidx = int(row[0])
            if fidx not in raw_player_boxes:
                continue
            ts, px, py = float(row[1]), float(row[2]), float(row[3])
            bf = ball_frames[fidx] if fidx < len(ball_frames) else None
            b2g = None
            if bf is not None and bf.tracked:
                gx, gy = (lg_x, lg_y) if abs(px - lg_x) <= abs(px - rg_x) else (rg_x, rg_y)
                b2g = math.hypot(float(bf.x) - gx, float(bf.y) - gy)
            best = None
            for cam_name in ("cam1", "cam2"):
                boxes = raw_player_boxes[fidx][cam_name]
                if len(boxes) == 0:
                    continue
                uv = geometry.reproject_point(cam_name, np.array([px, py, 0.0]))
                if uv is None or not np.all(np.isfinite(uv)):
                    continue
                dists = np.hypot(0.5 * (boxes[:, 0] + boxes[:, 2]) - uv[0], boxes[:, 3] - uv[1])
                bi = int(np.argmin(dists))
                if dists[bi] > 90.0:
                    continue
                b = tuple(float(v) for v in boxes[bi])
                bh = b[3] - b[1]
                if bh < 75.0:
                    continue
                max_iou = max((box_iou(b, tuple(float(v) for v in boxes[j])) for j in range(len(boxes)) if j != bi), default=0.0)
                cand = CropObservation(fidx, ts, cam_name, b, bh, 100.0, max_iou, b2g)
                if best is None or cand.quality > best.quality:
                    best = cand
            if best is not None:
                obs_by_track[gid].append(best)

    selected_obs: dict[int, list[CropObservation]] = {}
    needed: dict[str, set[int]] = {"cam1": set(), "cam2": set()}
    obs_cf: dict[tuple[str, int], list[tuple[int, CropObservation]]] = defaultdict(list)
    for gid in players:
        sel = select_stratified_crops(obs_by_track.get(gid, []), num_crops=24, min_frame_gap=10)
        if sel:
            selected_obs[gid] = sel
            for o in sel:
                needed[o.camera_id].add(o.frame_idx)
                obs_cf[(o.camera_id, o.frame_idx)].append((gid, o))

    padded_map: dict[tuple, np.ndarray] = {}
    torso_wf: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for cam_name in ("cam1", "cam2"):
        want = needed[cam_name]
        if not want:
            continue
        fobj = open(chunk_dir / f"{cam_name}.mp4", "rb")
        dec_c = nvc.CreateSimpleDecoder(fobj, useDeviceMemory=True, outputColorType=nvc.OutputColorType.RGBP)
        for fidx in range(max(want) + 1):
            b_imgs = dec_c.get_batch_frames(1)
            if not b_imgs:
                break
            if fidx not in want:
                continue
            img = np.ascontiguousarray(torch.from_dlpack(b_imgs[0]).permute(1, 2, 0).flip(-1).cpu().numpy())
            Hi, Wi = img.shape[:2]
            for gid, o in obs_cf[(cam_name, fidx)]:
                pc = extract_padded_player_crop(img, o.box_xyxy)
                if pc is not None:
                    padded_map[(cam_name, fidx, o.box_xyxy)] = pc
                if o.max_other_iou <= 0.10:
                    x1, y1, x2, y2 = o.box_xyxy
                    bw, bh = x2 - x1, y2 - y1
                    tx1, tx2 = max(0, int(round(x1 + 0.22 * bw))), min(Wi, int(round(x1 + 0.78 * bw)))
                    ty1, ty2 = max(0, int(round(y1 + 0.18 * bh))), min(Hi, int(round(y1 + 0.50 * bh)))
                    if tx2 - tx1 >= 10 and ty2 - ty1 >= 10:
                        torso_wf[gid].append((fidx, img[ty1:ty2, tx1:tx2].copy()))
                    lr = extract_torso_lab(img, o.box_xyxy)
                    if lr is not None:
                        players[gid].appearance_samples.append(AppearanceSample(fidx, o.timestamp_s, cam_name, lr[0], lr[1]))
        fobj.close()
        del dec_c

    def _load(obs: CropObservation):
        return padded_map.get((obs.camera_id, obs.frame_idx, obs.box_xyxy))

    qwen = QwenIdentityBackend("Qwen/Qwen2.5-VL-3B-Instruct")
    for gid in [g for g, _ in sorted(players.items(), key=lambda kv: -len(kv[1].frames))[:6]]:
        sel4 = select_stratified_crops(selected_obs.get(gid, []), num_crops=4, min_frame_gap=20)
        crops4 = [c for c in (_load(o) for o in sel4) if c is not None]
        if crops4:
            ans = qwen.query_player(gid, crops4)
            if ans.bib_color:
                players[gid].bib_color = ans.bib_color
    dom_colors = discover_dominant_team_colors(players) or ("blue", "red")

    siglip = SiglipTorsoEmbedder("google/siglip-base-patch16-224", device="cuda")
    per_crop, _ = siglip.score_crops_zero_shot(torso_wf, dom_colors[0], dom_colors[1])
    del siglip
    torch.cuda.empty_cache()

    players, zs_probs = split_team_swaps(players, per_crop, min_segment_frames=20)

    sub_obs: dict[int, list[CropObservation]] = defaultdict(list)
    flat_obs = [o for lst in selected_obs.values() for o in lst]
    for gid, tr in players.items():
        tr_xy = {int(r[0]): (float(r[2]), float(r[3])) for r in tr.frames}
        for o in flat_obs:
            if o.frame_idx not in tr_xy:
                continue
            uv = geometry.reproject_point(o.camera_id, np.array([tr_xy[o.frame_idx][0], tr_xy[o.frame_idx][1], 0.0]))
            if uv is not None and np.all(np.isfinite(uv)):
                if math.hypot(0.5 * (o.box_xyxy[0] + o.box_xyxy[2]) - uv[0], o.box_xyxy[3] - uv[1]) <= 90.0:
                    sub_obs[gid].append(o)

    resolver = ProgressiveIdentityResolver(qwen, max_rounds=3, crops_per_round=4, min_frame_gap=15, gk_candidates_per_side=3)
    resolver.resolve(players, sub_obs, _load, pitch)
    del qwen
    torch.cuda.empty_cache()
    HF_VOL.commit()

    classify_teams(players, pitch, siglip_zs_probs=zs_probs)
    players = merge_fragmented_tracks(players)
    classify_teams(players, pitch, siglip_zs_probs=zs_probs)

    bundle = MatchBundle(
        metadata={"match_id": match_id, "chunk_id": chunk_id, "fps": fps, "n_frames": actual_pairs},
        players=players,
        ball=ball_frames,
    )
    bundle.save(bundle_out)
    MATCH_VOL.commit()
    return {
        "chunk_id": chunk_id,
        "cached": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_players": len(players),
        "ball_tracked": sum(1 for b in ball_frames if b.tracked),
        "n_frames": actual_pairs,
    }


@app.local_entrypoint()
def main(
    match_id: str = "demo_match",
    cam1: str = "outputs/modal_a100_unified_2min/inputs/cam1.mp4",
    cam2: str = "outputs/modal_a100_unified_2min/inputs/cam2.mp4",
    duration_s: float = 120.0,
    chunk_s: float = 300.0,
    overlap_s: float = 10.0,
    fps: float = 25.0,
    force: bool = False,
):
    sys.path.insert(0, str(ROOT / "src"))
    from soccer_analyzer.analytics import (
        classify_teams,
        compute_match_metrics,
        detect_events,
        detect_offside_checks,
        merge_fragmented_tracks,
    )
    from soccer_analyzer.match_pipeline import (
        MatchBundle,
        cut_synced_chunk_ffmpeg,
        load_pitch_geometry,
        plan_chunks,
        stitch_match_chunks,
    )

    specs = plan_chunks(duration_s, chunk_s=chunk_s, overlap_s=overlap_s, fps=fps)
    print(f"Planned {len(specs)} parallel GPU chunks for {match_id} ({duration_s:.1f}s):")
    for s in specs:
        print(f"  chunk_{s.chunk_id:02d}: [{s.start_s:.1f}s .. {s.end_s:.1f}s] core=[{s.core_start_s:.1f}s .. {s.core_end_s:.1f}s] ({s.n_frames} frames)")

    # 1. Cut synced 4K chunks locally & upload to Modal Volume
    work_dir = ROOT / "outputs" / "sharded_matches" / match_id
    chunks_dir = work_dir / "chunks"
    jobs = []
    with MATCH_VOL.batch_upload(force=True) as batch:
        for s in specs:
            c1_out, c2_out = cut_synced_chunk_ffmpeg(cam1, cam2, chunks_dir, s)
            batch.put_file(str(c1_out), f"{match_id}/chunk_{s.chunk_id:02d}/cam1.mp4")
            batch.put_file(str(c2_out), f"{match_id}/chunk_{s.chunk_id:02d}/cam2.mp4")
            jobs.append({"match_id": match_id, "chunk_id": s.chunk_id, "n_frames": s.n_frames, "fps": fps, "force": force})

    # 2. MAP: Process all chunks in parallel across N Modal A100 GPUs!
    print(f"\nLaunching {len(jobs)} parallel Modal A100 workers via .map()...")
    results = list(process_chunk.map(jobs))
    for r in results:
        print(" ", r)

    # 3. REDUCE: Download chunk bundles, stitch across ±overlap_s seams, and run full-match analytics
    chunk_bundles = []
    for s in specs:
        raw = b"".join(MATCH_VOL.read_file(f"{match_id}/chunk_{s.chunk_id:02d}/chunk_bundle.json"))
        chunk_bundles.append(MatchBundle.from_dict(json.loads(raw.decode("utf-8"))))

    pitch = load_pitch_geometry(ROOT / "assets/scenes/futsal_final_v1/scene.json")
    full_bundle = stitch_match_chunks(chunk_bundles, specs)
    team_info = classify_teams(full_bundle.players, pitch)
    full_bundle.players = merge_fragmented_tracks(full_bundle.players)
    team_info = classify_teams(full_bundle.players, pitch)
    attack_dirs = team_info.get("attack_directions", {"team_a": 1, "team_b": -1})

    full_bundle.events = detect_events(full_bundle.ball, full_bundle.players, pitch, attack_dirs=attack_dirs)
    full_bundle.offside_checks = detect_offside_checks(full_bundle.events, full_bundle.ball, full_bundle.players, pitch, attack_dirs=attack_dirs)
    metrics = compute_match_metrics(full_bundle, pitch, attack_dirs=attack_dirs)
    full_bundle.analytics = {
        "attack_directions": metrics["attack_directions"],
        "summary": metrics["summary"],
        "player_stats": metrics["player_stats"],
        "pass_network": metrics["pass_network"],
        "shot_map": metrics["shot_map"],
    }
    out_json = work_dir / "full_match_data.json"
    full_bundle.save(out_json)
    print(f"\nSaved stitched full-match bundle to {out_json}")
    print(json.dumps(metrics["summary"], indent=2))
