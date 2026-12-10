# Soccer Analyzer

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-red" />
  <img src="https://img.shields.io/badge/CUDA%20%2F%20TensorRT-recommended-76B900" />
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" />
</p>

An end-to-end dual-camera **3D soccer tracking, analytics, and broadcast AR** pipeline. It fuses synchronized 4K camera feeds onto a calibrated 3D pitch coordinate system to track all players and the 3D ball continuously, resolve jersey numbers and teams automatically, detect match events, and render a 2×2 broadcast telemetry quad (dual AR camera feeds, a true 3D tactical view with a 2D minimap, and a live stats board).

Turkish documentation: [README_TR.md](README_TR.md)

---

## Demo

**2×2 Pro Broadcast AR Quad (Dual 4K AR + 3D Tactical View + Live Telemetry)**

![Soccer Analyzer 3D Goal Demo](media/demo_goal.gif)

---

## Features

- **Calibrated Dual-Camera 3D Player Tracking** — Per-frame multi-view 2D-to-3D clustering fed into an IMM-UKF + RTS smoother with occlusion-aware updates
- **Closed-World 3D Ghost Memory Bank + ReID** — GPU-resident SigLIP ReID embeddings with pitch-background mean-centering (kit-agnostic, works on striped jerseys) and a 3D Ghost Memory Bank that re-binds players via global Hungarian assignment after occlusions
- **3D Ball Tracking & Blind-Spot Recovery** — 4-core offline IMM-UKF + ORU-3D ball tracking with bidirectional monocular recovery inside single-camera blind spots
- **Progressive VLM Identity & Team Classification** — Multi-round Qwen2.5-VL queries on unresolved tracks for jersey numbers and goalkeeper gloves, paired with a SigLIP zero-shot ensemble for automatic team assignment
- **3D Physics-First Event & Offside Engine** — Automatic detection of touches, passes, turnovers, full-pitch shot speeds (km/h), calibrated 3D goal-plane crossings, and FIFA Semi-Automated 3D Offside (SAOT) checks
- **2×2 Pro Broadcast AR Quad** — Dual calibrated camera AR overlays (ground rings, kinetic pass arcs, optical-radar shot callouts, 3-tier shot/goal VFX), a true 3D isometric tactical view with a 1/16-area 2D minimap, and a live animated match stats board

---

## How It Works

```text
Synchronized 4K Dual-Camera Feeds (CAM1 + CAM2) + Camera Calibration
    │
    ▼
Stage 1: Detection & 3D Player Tracking
  ├─ TensorRT / YOLO detection (players & ball)
  ├─ Multi-view 2D → 3D ground clustering
  └─ Closed-World 3D Ghost Memory Bank + Background-Centered SigLIP ReID
    │
    ▼
Stage 2: 3D Ball Tracking
  └─ 4-core IMM-UKF + ORU-3D + Bidirectional Monocular Blind-Spot Recovery
    │
    ▼
Stage 3: Identity & Team Resolution
  ├─ Progressive Qwen2.5-VL (jersey numbers & goalkeeper gloves)
  └─ SigLIP Zero-Shot + VLM Ensemble (teams & goalkeepers)
    │
    ▼
Stage 4: 3D Match Analytics
  └─ Touches, passes, turnovers, shot speed (km/h), 3D goals, SAOT offside, live metrics
    │
    ▼
Stage 5: 2×2 Broadcast AR Quad Render (1920×1080 @ 25 fps)
  ├─ Top-Left / Top-Right : Calibrated CAM1 & CAM2 Broadcast AR + Shot/Goal VFX
  ├─ Bottom-Left          : 3D Tactical View (true Z ball altitude) + 2D Minimap
  └─ Bottom-Right         : Live Match Stats Board + Shot Power Gauge
```

---

## Models and Libraries

| Component | Role | Link |
|---|---|---|
| Ultralytics YOLO / TensorRT | Fast 4K player and ball detection on dual camera streams. | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| SigLIP (`siglip-base-patch16-224`) | GPU-resident ReID embeddings (background mean-centered) and zero-shot team classification. | [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |
| Qwen2.5-VL-3B-Instruct | Progressive VLM resolution for jersey numbers, bib colors, and goalkeeper gloves. | [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| SciPy / NumPy | IMM-UKF / RTS smoothing, linear sum assignment (Hungarian), 3D geometry. | [SciPy](https://scipy.org/) |
| OpenCV & Pillow | 3D projection, Broadcast AR rendering, TrueType typography, video encoding. | [OpenCV](https://opencv.org/) |
| PyTorch & PyNvVideoCodec | GPU tensor pipeline, NVDEC 4K hardware decoding, ROI-Align ReID extraction. | [PyTorch](https://pytorch.org/) |
| Modal | Serverless A100 GPU execution and multi-GPU sharded full-match runner. | [Modal](https://modal.com/) |

---

## Project Structure

```text
src/soccer_analyzer/
├── geometry.py              # Calibrated dual-camera projection, undistortion & 3D triangulation
├── unified.py               # Unified player + 4-core offline ball tracking & monocular recovery
├── ball_tracking/           # 3D IMM-UKF, ORU-3D, wall bounds, measurement selection
├── player_tracking/         # Multi-view 3D clustering, Closed-World Ghost Memory Bank, UKF/RTS
├── match_pipeline/          # Canonical versioned MatchBundle schema, chunking & cross-chunk stitching
├── analytics/               # Progressive Qwen2.5-VL identity, team/GK classification, events, SAOT offside, metrics
├── ar/                      # Broadcast AR overlays, 3D tactical view + minimap, kinetic VFX engine, stats board
└── clips/                   # Automated highlight clip cutting
tools/
├── benchmark/               # Modal A100 2-minute Broadcast VFX pipeline
├── match/                   # Multi-GPU sharded full-match Modal runner
└── render/                  # Local Broadcast AR / VFX renderer from MatchBundle JSON
tests/
└── fixtures/                # Synthetic camera & pitch geometry fixtures (zero real venue data)
```

---

## Setup

### 1. Prerequisites

- Python 3.11+
- CUDA-capable GPU (recommended) or a [Modal](https://modal.com/) account for cloud A100 execution
- `ffmpeg` installed on PATH

### 2. Clone and install

```bash
git clone https://github.com/hasan-bakr/Soccer_Analyzer.git
cd Soccer_Analyzer

conda create -n soccer_analyzer python=3.11 -y
conda activate soccer_analyzer

pip install -e ".[dev]"
```

### 3. Run unit tests (synthetic fixtures)

All tests use synthetic camera and pitch fixtures — no external datasets, videos, or proprietary calibrations are required:

```bash
pytest -q
```

---

## Usage

### Bring Your Own Footage & Calibration

This repository intentionally excludes venue calibrations, model weights, and match videos. To run on your own dual-camera footage, provide:

1. Synchronized camera videos (`cam1.mp4`, `cam2.mp4`)
2. A dual-camera calibration file (`cameras.json` — intrinsics, distortion, extrinsics)
3. A pitch/goal geometry file (`scene.json` — field markings, physical wall bounds, 3D goal planes)
4. A trained player/ball detector weight file (`.pt` or TensorRT `.engine`)

### Local Broadcast Render (from a saved `MatchBundle` JSON)

```bash
python tools/render/render_broadcast_local.py \
  --bundle outputs/match/broadcast_match_data.json \
  --cam1   data/cam1.mp4 \
  --cam2   data/cam2.mp4 \
  --cal    assets/calibration/cameras.json \
  --scene  assets/scenes/scene.json \
  --out    outputs/match/broadcast_vfx.mp4
```

### Serverless A100 Run on Modal

```bash
modal run tools/benchmark/modal_a100_broadcast_2min.py
```

For full-match sharded multi-GPU execution, see [`tools/match/modal_match_runner.py`](tools/match/modal_match_runner.py).

---

## License & Provenance

- Code in this repository is self-contained and tested exclusively against synthetic fixtures.
- External match footage, camera calibrations, and model weights are excluded from version control via `.gitignore`.
