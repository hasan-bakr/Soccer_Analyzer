from pathlib import Path
import json
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/bench")
OUT = ROOT / "outputs/modal_a100_tensorrt_benchmark"
GPU_TYPE = "A100"
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
         .pip_install("torch==2.9.1", "torchvision==0.24.1", "ultralytics==8.4.209", "opencv-python==4.12.0.88", "scipy", "tensorrt-cu12==10.13.3.9")
         .env({"PYTHONPATH": "/bench/src", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}))
if modal.is_local():
    image = (image.add_local_dir(ROOT / "src", "/bench/src")
             .add_local_dir(ROOT / "tools/ball_tracking", "/bench/tools/ball_tracking")
             .add_local_dir(OUT / "inputs", "/bench/inputs"))
app = modal.App(f"soccer-analyzer-{GPU_TYPE.lower()}-tensorrt-benchmark")

@app.function(image=image, gpu=GPU_TYPE, cpu=4, memory=6144, timeout=900)
def benchmark(expected_gpu):
    import csv
    import io
    import subprocess
    import sys
    import tempfile
    from collections import defaultdict
    from time import perf_counter
    import cv2
    import numpy as np
    import torch
    import ultralytics
    import tensorrt
    from ultralytics import YOLO
    from soccer_analyzer.geometry import CameraGeometry

    inputs = Path("/bench/inputs")
    model_path = inputs / "small.pt"
    calibration = inputs / "cameras.json"
    geometry = CameraGeometry.load(calibration)
    cv2.setNumThreads(2)
    gpu = torch.cuda.get_device_name()
    assert expected_gpu.upper() in gpu.upper(), gpu
    cams = ("cam1", "cam2")
    paths = [inputs / f"{cam}.mp4" for cam in cams]
    first = cv2.VideoCapture(str(paths[0]))
    fps = first.get(cv2.CAP_PROP_FPS)
    ok, warm = first.read()
    first.release()
    assert ok and warm.shape[:2] == (2160, 3840)
    options = dict(imgsz=[1728, 3072], device=0, quantize=16, rect=False,
                   conf=.5, classes=[0, 1], verbose=False)
    start = perf_counter()
    models = {}
    cold = {}
    for backend, path in [("pytorch", model_path), ("tensorrt", inputs / "small.engine")]:
        start = perf_counter()
        predictor = YOLO(str(path), task="detect")
        predictor.predict(warm, **options, end2end=False)
        torch.cuda.synchronize()
        assert predictor.predictor.model.names == {0:"ball",1:"player"}
        cold[backend] = perf_counter() - start
        models[backend] = predictor
    trial_rows = []
    summaries = []
    final_video = None
    for repeat, backend in enumerate(["pytorch", "tensorrt"] * 3, 1):
        yolo = models[backend]
        yolo.predict(warm, **options, end2end=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(f"Trial {repeat}/6, backend={backend}", flush=True)
        cap = [cv2.VideoCapture(str(p)) for p in paths]
        assert all(c.isOpened() for c in cap)
        times = defaultdict(float)
        rows, boxes_by_pair, views = [], [], []
        started = perf_counter()
        try:
            for i in range(250):
                t = perf_counter()
                read = [c.read() for c in cap]
                assert all(ok and im.shape[:2] == (2160,3840) for ok,im in read), i
                frames = [im for _, im in read]
                times["decode"] += perf_counter() - t
                t = perf_counter()
                pred = [yolo.predict(frame, **options, end2end=False)[0] for frame in frames]
                boxes = [p.boxes.data.cpu().numpy() for p in pred]
                torch.cuda.synchronize()
                times["yolo_total"] += perf_counter() - t
                for key in ("preprocess","inference","postprocess"):
                    times["yolo_" + key] += sum(p.speed[key] for p in pred) / 1000
                t = perf_counter()
                observations = []
                for cam, det in zip(cams, boxes):
                    ball = det[det[:,5] == 0]
                    if len(ball):
                        x1,y1,x2,y2,confidence,_ = ball[ball[:,4].argmax()]
                        observations.append(dict(camera_id=cam, pixel_xy=[float((x1+x2)/2),float((y1+y2)/2)], confidence=float(confidence)))
                row = dict(timestamp_s=i/fps, observations=observations)
                if len(observations) == 2:
                    a,b = (o["pixel_xy"] for o in observations)
                    xyz = geometry.triangulate_ball_point(a,b)
                    if xyz is not None and geometry.triangulation_reprojection_error(a,b,xyz)["max"] < 100:
                        row["stereo_seed"] = [float(xyz[0]),float(xyz[1]),max(0.,float(xyz[2]*geometry.z_height_sign))]
                rows.append(row)
                boxes_by_pair.append(boxes)
                times["observations_stereo"] += perf_counter() - t
                t = perf_counter()
                views.append([cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA) for im in frames])
                times["preview_resize"] += perf_counter() - t
        finally:
            for c in cap: c.release()

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "observations.jsonl"
            t = perf_counter()
            source.write_text("".join(json.dumps(r)+"\n" for r in rows))
            times["observations_write"] += perf_counter() - t
            replay = tmp / "replay"
            t = perf_counter()
            subprocess.run([sys.executable, "/bench/tools/ball_tracking/replay_imm_offline.py",
                            "--input", str(source), "--calibration", str(calibration),
                            "--output", str(replay)], check=True, stdout=subprocess.DEVNULL)
            track = [json.loads(line) for line in (replay/"frames.jsonl").read_text().splitlines()]
            times["ball_ukf_imm"] += perf_counter() - t
            assert len(track) == len(views)
            video = tmp / "preview.mp4"
            enc = subprocess.Popen(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","bgr24",
                                    "-s","1920x1140","-r",str(fps),"-i","-","-c:v","libx264",
                                    "-threads","4","-preset","fast","-crf","21","-pix_fmt","yuv420p",
                                    "-movflags","+faststart",str(video)],stdin=subprocess.PIPE)
            scene = cv2.resize(cv2.imread(str(inputs/"final_3d.png")),(960,600))
            from matplotlib.figure import Figure
            from mpl_toolkits.mplot3d import proj3d
            fig = Figure(figsize=(16,10),dpi=60)
            ax = fig.add_axes([.015,.09,.97,.79],projection="3d",computed_zorder=False)
            ax.set(xlim=(-3,45),ylim=(-3,26.3),zlim=(-.1,8))
            ax.set_box_aspect((48,29.3,9))
            ax.view_init(35,-58)
            ax.set_proj_type("ortho")
            ax.apply_aspect()
            matrix = ax.get_proj()
            intro = (220,230,230)
            for row, panels, dets in zip(track, views, boxes_by_pair):
                t = perf_counter()
                xyz = row.get("offline",{}).get("smoothed_x",row["xyz_m"])
                for cam, panel, det in zip(cams,panels,dets):
                    for x1,y1,x2,y2,_,cls in det:
                        cv2.rectangle(panel,(round(x1/4),round(y1/4)),(round(x2/4),round(y2/4)),
                                      (255,170,70) if cls==1 else (0,235,255),1)
                    if xyz is not None:
                        x,y,z=xyz[:3]
                        uv=np.array(geometry.reproject_point(cam,(x,y,z/geometry.z_height_sign)))/4
                        if np.isfinite(uv).all() and 0<=uv[0]<960 and 0<=uv[1]<540:
                            cv2.circle(panel,tuple(np.rint(uv).astype(int)),13,(65,255,85),2)
                lower=np.full((600,1920,3),scene[0,0],np.uint8)
                lower[:,480:1440]=scene
                if xyz is not None:
                    x,y,z=xyz[:3]
                    proj=proj3d.proj_transform(x,y,z,matrix)
                    px,py=ax.transData.transform(proj[:2])
                    cv2.circle(lower,(480+round(px),600-round(py)),7,(65,255,85),-1)
                    cv2.putText(lower,f"X {x:.2f} Y {y:.2f} Z {z:.2f} m",(1450,60),0,.7,intro,1)
                canvas=np.vstack((np.hstack(panels),lower))
                times["draw"] += perf_counter()-t
                t=perf_counter()
                enc.stdin.write(canvas.tobytes())
                times["encode_pipe"] += perf_counter()-t
            t=perf_counter()
            enc.stdin.close()
            assert enc.wait()==0
            times["encode_pipe"] += perf_counter()-t
            times["total"] = perf_counter()-started
            if repeat==6:
                final_video = video.read_bytes()
            stats=dict(trial=repeat,backend=backend,frame_pairs=len(track),
                       ball_boxes=sum(int((d[:,5]==0).sum()) for pair in boxes_by_pair for d in pair),
                       player_boxes=sum(int((d[:,5]==1).sum()) for pair in boxes_by_pair for d in pair),
                       final_positions=sum(r.get("offline",{}).get("smoothed_x",r["xyz_m"]) is not None for r in track),
                       offline_frames=sum(r["offline_applied"] for r in track), **times)
            trial_rows.append(stats)
            print(json.dumps(stats),flush=True)
        del views, boxes_by_pair
    from statistics import median
    for backend in models:
        subset=[row for row in trial_rows if row["backend"]==backend]
        summaries.append(dict(backend=backend, **{k:median(row[k] for row in subset) for k in subset[0] if k not in {"trial","backend"}}))
    return dict(gpu=gpu,fps=fps,torch=torch.__version__,ultralytics=ultralytics.__version__, tensorrt=tensorrt.__version__,
                cpu_requested=4, ram_requested_mib=6144, warmup_s=cold,trials=trial_rows,medians=summaries), final_video

@app.local_entrypoint()
def main():
    import csv
    report, video = benchmark.remote(GPU_TYPE)
    (OUT/"timings.json").write_text(json.dumps(report,indent=2)+"\n")
    with (OUT/"timings.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(report["trials"][0]))
        writer.writeheader()
        writer.writerows(report["trials"])
    (OUT/"preview.mp4").write_bytes(video)
    print(json.dumps(report["medians"],indent=2))
