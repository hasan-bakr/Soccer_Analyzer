"""Interactive 4K web app to adjust camera calibration keypoints and verify solvePnP."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import webbrowser

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from soccer_analyzer.geometry import CameraGeometry

HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<title>Soccer Analyzer — 4K Keypoint & Kalibrasyon Aracı</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, sans-serif; }
  body { background: #101818; color: #e6f0ec; display: flex; height: 100vh; overflow: hidden; }
  #main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  #topbar {
    height: 46px; background: #162222; border-bottom: 1px solid #253838;
    display: flex; align-items: center; gap: 10px; padding: 0 12px; font-size: 13px;
  }
  button {
    background: #233838; color: #e6f0ec; border: 1px solid #355252; border-radius: 5px;
    padding: 5px 11px; cursor: pointer; font-size: 13px;
  }
  button:hover { background: #2d4949; }
  button.active { background: #2f7d57; border-color: #49b37e; font-weight: 600; }
  button.primary { background: #1f6f8b; border-color: #3da5c9; font-weight: 600; }
  button.save { background: #2b7a4b; border-color: #4bd182; font-weight: 600; }
  #canvas-wrap { flex: 1; position: relative; overflow: hidden; cursor: crosshair; background: #0a1010; }
  canvas { display: block; width: 100%; height: 100%; }
  #statusbar {
    height: 30px; background: #162222; border-top: 1px solid #253838;
    display: flex; align-items: center; justify-content: space-between; padding: 0 12px; font-size: 12px; color: #a7c4ba;
  }
  #sidebar {
    width: 320px; background: #141f1f; border-left: 1px solid #253838;
    display: flex; flex-direction: column; overflow: hidden;
  }
  #sidebar h3 { padding: 10px 12px; font-size: 13px; border-bottom: 1px solid #253838; color: #9fd6bc; }
  #metrics {
    padding: 10px 12px; font-size: 12px; border-bottom: 1px solid #253838;
    background: #111b1b; line-height: 1.5; white-space: pre-wrap;
  }
  #point-list { flex: 1; overflow-y: auto; padding: 6px; }
  .pt-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 8px; border-radius: 4px; cursor: pointer; font-size: 12px; margin-bottom: 2px;
  }
  .pt-row:hover { background: #1f3030; }
  .pt-row.selected { background: #264d3d; border: 1px solid #49b37e; }
  .pt-tag { font-size: 10px; padding: 1px 5px; border-radius: 3px; background: #273b3b; color: #9ec5b7; }
  .pt-tag.goal { background: #4a3525; color: #f5b971; }
  .pt-err { font-size: 11px; color: #8ad8b0; font-variant-numeric: tabular-nums; }
  .pt-err.bad { color: #ff7b7b; font-weight: 600; }
  .help { padding: 8px 12px; font-size: 11px; color: #8aa79d; border-top: 1px solid #253838; line-height: 1.45; }
</style>
</head>
<body>
<div id="main">
  <div id="topbar">
    <button id="btn-cam1" class="active" onclick="setCam('cam1')">1: CAM1</button>
    <button id="btn-cam2" onclick="setCam('cam2')">2: CAM2</button>
    <label style="display:flex;align-items:center;gap:4px;margin-left:6px;">
      <input type="checkbox" id="chk-old-lines" checked onchange="draw()" /> Eski çizgiler (sarı)
    </label>
    <label style="display:flex;align-items:center;gap:4px;">
      <input type="checkbox" id="chk-new-lines" checked onchange="draw()" /> Yeni solvePnP (turkuaz)
    </label>
    <button onclick="resetView()">Görünümü Sıfırla (R)</button>
    <button class="primary" onclick="runSolve()">Kalibrasyonu Test Et (solvePnP)</button>
    <button class="save" onclick="saveAll()">Kaydet</button>
  </div>
  <div id="canvas-wrap"><canvas id="cv"></canvas></div>
  <div id="statusbar">
    <span id="cursor-info">x: -, y: - | zoom: 1.0x</span>
    <span id="save-status">Hazır</span>
  </div>
</div>
<div id="sidebar">
  <h3>Kalibrasyon Özeti</h3>
  <div id="metrics">Henüz solvePnP çalıştırılmadı.
Noktaları sürükleyip "Kalibrasyonu Test Et" butonuna bas.</div>
  <h3>Noktalar (<span id="cam-title">CAM1</span>)</h3>
  <div id="point-list"></div>
  <div class="help">
    <b>Kontroller:</b><br/>
    • <b>Tekerlek:</b> İmleç merkezli 4K yakınlaştırma<br/>
    • <b>Sağ tık / Space + Sürükle:</b> Kaydır (Pan)<br/>
    • <b>Sol tık Sürükle:</b> Noktayı taşı (veya listeden seçip tıkla)<br/>
    • <b>Ok tuşları:</b> Seçili noktayı ±1 px kaydır (<b>Shift</b>: ±0.25 px)<br/>
    • <b>1 / 2:</b> CAM1 / CAM2 geçişi
  </div>
</div>

<script>
const state = {
  cam: 'cam1',
  imgs: { cam1: null, cam2: null },
  points: { cam1: {}, cam2: {} },
  groundIds: new Set(),
  oldLines: { cam1: [], cam2: [] },
  newLines: { cam1: [], cam2: [] },
  pointErrs: { cam1: {}, cam2: {} },
  selectedId: null,
  draggingId: null,
  panning: false,
  spaceDown: false,
  lastMouse: { x: 0, y: 0 },
  scale: 0.4,
  tx: 0,
  ty: 0,
};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
const wrap = document.getElementById('canvas-wrap');

function resizeCanvas() {
  cv.width = wrap.clientWidth;
  cv.height = wrap.clientHeight;
  draw();
}
window.addEventListener('resize', resizeCanvas);

function screenToImg(sx, sy) {
  return [(sx - state.tx) / state.scale, (sy - state.ty) / state.scale];
}
function imgToScreen(ix, iy) {
  return [ix * state.scale + state.tx, iy * state.scale + state.ty];
}

function resetView() {
  const img = state.imgs[state.cam];
  if (!img) return;
  const sx = cv.width / img.width;
  const sy = cv.height / img.height;
  state.scale = Math.min(sx, sy) * 0.98;
  state.tx = (cv.width - img.width * state.scale) / 2;
  state.ty = (cv.height - img.height * state.scale) / 2;
  draw();
}

function setCam(cam) {
  state.cam = cam;
  state.selectedId = null;
  document.getElementById('btn-cam1').classList.toggle('active', cam === 'cam1');
  document.getElementById('btn-cam2').classList.toggle('active', cam === 'cam2');
  document.getElementById('cam-title').textContent = cam.toUpperCase();
  renderList();
  draw();
}

function renderList() {
  const list = document.getElementById('point-list');
  const pts = state.points[state.cam];
  const errs = state.pointErrs[state.cam] || {};
  const ids = Object.keys(pts).sort((a, b) => Number(a) - Number(b));
  list.innerHTML = '';
  for (const id of ids) {
    const [x, y] = pts[id];
    const isGround = state.groundIds.has(id);
    const err = errs[id];
    const row = document.createElement('div');
    row.className = 'pt-row' + (state.selectedId === id ? ' selected' : '');
    row.onclick = () => {
      state.selectedId = id;
      // Center smoothly on point if zoomed in
      if (state.scale >= 1.2) {
        state.tx = cv.width / 2 - x * state.scale;
        state.ty = cv.height / 2 - y * state.scale;
      }
      renderList();
      draw();
    };
    const errHtml = err !== undefined
      ? `<span class="pt-err ${err > 8 ? 'bad' : ''}">${err.toFixed(1)}px</span>`
      : '';
    row.innerHTML = `
      <span><b>P${id}</b> <span class="pt-tag ${isGround ? '' : 'goal'}">${isGround ? 'zemin' : 'kale üst'}</span></span>
      <span>${x.toFixed(1)}, ${y.toFixed(1)} ${errHtml}</span>
    `;
    list.appendChild(row);
  }
}

function drawLines(lines, color, width) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  for (const poly of lines) {
    if (poly.length < 2) continue;
    ctx.beginPath();
    for (let i = 0; i < poly.length; i++) {
      const [sx, sy] = imgToScreen(poly[i][0], poly[i][1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.stroke();
  }
}

function draw() {
  ctx.clearRect(0, 0, cv.width, cv.height);
  const img = state.imgs[state.cam];
  if (!img) return;
  ctx.save();
  ctx.imageSmoothingEnabled = state.scale < 2.0;
  ctx.drawImage(img, state.tx, state.ty, img.width * state.scale, img.height * state.scale);
  ctx.restore();

  if (document.getElementById('chk-old-lines').checked) {
    drawLines(state.oldLines[state.cam] || [], 'rgba(255, 220, 40, 0.70)', 1.5);
  }
  if (document.getElementById('chk-new-lines').checked) {
    drawLines(state.newLines[state.cam] || [], 'rgba(40, 240, 255, 0.90)', 2.0);
  }

  const pts = state.points[state.cam];
  for (const [id, [ix, iy]] of Object.entries(pts)) {
    const [sx, sy] = imgToScreen(ix, iy);
    const sel = state.selectedId === id;
    const isGround = state.groundIds.has(id);
    const r = sel ? 8 : 6;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fillStyle = sel ? 'rgba(255, 80, 80, 0.35)' : (isGround ? 'rgba(60, 255, 120, 0.25)' : 'rgba(255, 180, 60, 0.25)');
    ctx.fill();
    ctx.lineWidth = sel ? 2.5 : 2;
    ctx.strokeStyle = sel ? '#ff4d4d' : (isGround ? '#3dff78' : '#ffb84d');
    ctx.stroke();

    // Crosshair center
    ctx.beginPath();
    ctx.moveTo(sx - 4, sy); ctx.lineTo(sx + 4, sy);
    ctx.moveTo(sx, sy - 4); ctx.lineTo(sx, sy + 4);
    ctx.stroke();

    ctx.font = sel ? 'bold 13px system-ui' : '12px system-ui';
    ctx.fillStyle = '#000';
    ctx.fillText('P' + id, sx + 9, sy - 5);
    ctx.fillStyle = sel ? '#ff8080' : (isGround ? '#7dffaa' : '#ffd080');
    ctx.fillText('P' + id, sx + 8, sy - 6);
  }
}

function findHitPoint(sx, sy) {
  const pts = state.points[state.cam];
  let best = null, bestD = 14;
  for (const [id, [ix, iy]] of Object.entries(pts)) {
    const [px, py] = imgToScreen(ix, iy);
    const d = Math.hypot(px - sx, py - sy);
    if (d < bestD) { bestD = d; best = id; }
  }
  return best;
}

cv.addEventListener('contextmenu', e => e.preventDefault());

cv.addEventListener('wheel', e => {
  e.preventDefault();
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const [ix, iy] = screenToImg(mx, my);
  const factor = e.deltaY < 0 ? 1.22 : 1 / 1.22;
  state.scale = Math.max(0.15, Math.min(16.0, state.scale * factor));
  state.tx = mx - ix * state.scale;
  state.ty = my - iy * state.scale;
  draw();
}, { passive: false });

cv.addEventListener('mousedown', e => {
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  state.lastMouse = { x: mx, y: my };
  if (e.button === 2 || e.button === 1 || state.spaceDown) {
    state.panning = true;
    wrap.style.cursor = 'grabbing';
    return;
  }
  if (e.button === 0) {
    const hit = findHitPoint(mx, my);
    if (hit) {
      state.selectedId = hit;
      state.draggingId = hit;
      renderList();
      draw();
    } else if (state.selectedId) {
      const [ix, iy] = screenToImg(mx, my);
      state.points[state.cam][state.selectedId] = [ix, iy];
      state.draggingId = state.selectedId;
      renderList();
      draw();
    }
  }
});

window.addEventListener('mousemove', e => {
  const rect = cv.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const [ix, iy] = screenToImg(mx, my);
  document.getElementById('cursor-info').textContent =
    `x: ${ix.toFixed(1)}, y: ${iy.toFixed(1)} | zoom: ${state.scale.toFixed(2)}x` +
    (state.selectedId ? ` | seçili: P${state.selectedId}` : '');

  if (state.panning) {
    state.tx += mx - state.lastMouse.x;
    state.ty += my - state.lastMouse.y;
    state.lastMouse = { x: mx, y: my };
    draw();
  } else if (state.draggingId) {
    state.points[state.cam][state.draggingId] = [ix, iy];
    renderList();
    draw();
  }
});

window.addEventListener('mouseup', () => {
  state.panning = false;
  state.draggingId = null;
  wrap.style.cursor = 'crosshair';
});

window.addEventListener('keydown', e => {
  if (e.code === 'Space') { state.spaceDown = true; wrap.style.cursor = 'grab'; }
  if (e.key === '1') setCam('cam1');
  if (e.key === '2') setCam('cam2');
  if (e.key === 'r' || e.key === 'R') resetView();
  if (state.selectedId && ['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key)) {
    e.preventDefault();
    const step = e.shiftKey ? 0.25 : 1.0;
    const p = state.points[state.cam][state.selectedId];
    if (e.key === 'ArrowLeft') p[0] -= step;
    if (e.key === 'ArrowRight') p[0] += step;
    if (e.key === 'ArrowUp') p[1] -= step;
    if (e.key === 'ArrowDown') p[1] += step;
    renderList();
    draw();
  }
});
window.addEventListener('keyup', e => {
  if (e.code === 'Space') { state.spaceDown = false; wrap.style.cursor = 'crosshair'; }
});

async function runSolve() {
  document.getElementById('save-status').textContent = 'solvePnP hesaplanıyor...';
  const res = await fetch('/api/solve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ points: state.points }),
  });
  const data = await res.json();
  state.newLines = data.lines;
  state.pointErrs = data.point_errors;
  document.getElementById('metrics').textContent = data.summary_text;
  document.getElementById('save-status').textContent = 'solvePnP güncellendi';
  renderList();
  draw();
}

async function saveAll() {
  document.getElementById('save-status').textContent = 'Kaydediliyor...';
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ points: state.points }),
  });
  const data = await res.json();
  state.newLines = data.lines;
  state.pointErrs = data.point_errors;
  document.getElementById('metrics').textContent = data.summary_text;
  document.getElementById('save-status').textContent = 'Kaydedildi: ' + data.saved_dir;
  renderList();
  draw();
}

async function init() {
  const res = await fetch('/api/init');
  const data = await res.json();
  state.points = data.points;
  state.groundIds = new Set(data.ground_ids);
  state.oldLines = data.old_lines;

  for (const cam of ['cam1', 'cam2']) {
    const img = new Image();
    img.src = '/image/' + cam + '.jpg';
    await new Promise(resolve => { img.onload = resolve; });
    state.imgs[cam] = img;
  }
  resizeCanvas();
  resetView();
  renderList();
  runSolve();
}
init();
</script>
</body>
</html>
"""


def _extract_jpeg(video_path: Path, t_s: float) -> bytes:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame at {t_s}s from {video_path}")
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _project_edges_from_camera(K, dist, world_to_cam, scene):
    rvec = cv2.Rodrigues(world_to_cam[:3, :3])[0]
    tvec = world_to_cam[:3, 3]
    pts = scene["field_points"]
    polylines = []
    for edge in scene["field_edges"]:
        p1 = np.array(pts[edge["a"]], dtype=float)
        p2 = np.array(pts[edge["b"]], dtype=float)
        samples = np.array([p1 * (1 - a) + p2 * a for a in np.linspace(0, 1, 20)])
        uv, _ = cv2.projectPoints(samples, rvec, tvec, K, dist)
        uv = uv.reshape(-1, 2)
        if np.isfinite(uv).all():
            polylines.append([[round(float(u), 1), round(float(v), 1)] for u, v in uv])
    return polylines


REAL_LANDMARK_IDS = {str(i) for i in range(1, 26)}


def _solve_cameras(base_cal_data, scene, points_by_cam):
    """Refit world_to_cam extrinsics for cam1 & cam2 using real Z=0 white-line landmarks."""
    new_cal = json.loads(json.dumps(base_cal_data))
    new_cal["status"] = "adjusted_from_keypoints_app"
    field_pts = scene["field_points"]
    lines = {}
    point_errors = {"cam1": {}, "cam2": {}}
    per_cam_stats = {}

    for cam in ("cam1", "cam2"):
        item = new_cal["cameras"][cam]
        K = np.asarray(item["K"], dtype=float)
        dist = np.asarray(item["dist"], dtype=float)
        w2c_init = np.asarray(item["world_to_cam"], dtype=float)
        rvec_init = cv2.Rodrigues(w2c_init[:3, :3])[0]
        tvec_init = w2c_init[:3, 3].reshape(3, 1)

        obj_pts, img_pts, ids = [], [], []
        for pid, xy in points_by_cam[cam].items():
            if pid in field_pts and pid in REAL_LANDMARK_IDS:
                obj_pts.append(field_pts[pid])
                img_pts.append(xy)
                ids.append(pid)
        obj_arr = np.asarray(obj_pts, dtype=float)
        img_arr = np.asarray(img_pts, dtype=float)

        ok, rvec, tvec = cv2.solvePnP(
            obj_arr, img_arr, K, dist,
            rvec=rvec_init.copy(), tvec=tvec_init.copy(),
            useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            raise RuntimeError(f"solvePnP failed for {cam}")
        rvec, tvec = cv2.solvePnPRefineLM(obj_arr, img_arr, K, dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = tvec.reshape(3)
        item["world_to_cam"] = w2c.tolist()

        proj, _ = cv2.projectPoints(obj_arr, rvec, tvec, K, dist)
        errs = np.linalg.norm(proj.reshape(-1, 2) - img_arr, axis=1)
        for pid, err in zip(ids, errs):
            point_errors[cam][pid] = float(err)
        per_cam_stats[cam] = (float(np.median(errs)), float(np.max(errs)), len(ids))
        lines[cam] = _project_edges_from_camera(K, dist, w2c, scene)

    # Compute two-camera ground disagreement using temporary CameraGeometry
    geom = CameraGeometry()
    geom.models = {}
    from soccer_analyzer.geometry import Camera
    for cam in ("cam1", "cam2"):
        it = new_cal["cameras"][cam]
        geom.models[cam] = Camera(
            np.asarray(it["K"], float), np.asarray(it["dist"], float),
            np.asarray(it["K_undistorted"], float), np.asarray(it["world_to_cam"], float),
        )
    geom.z_height_sign = float(new_cal["height_sign"])
    geom.field_length_m, geom.field_width_m = new_cal["field_dimensions_m"]
    geom.field_x_min, geom.field_x_max, geom.field_y_min, geom.field_y_max = new_cal["field_display_bounds"]

    common = sorted(
        (set(points_by_cam["cam1"]) & set(points_by_cam["cam2"]) & set(field_pts) & REAL_LANDMARK_IDS),
        key=int,
    )
    disagrees = []
    for pid in common:
        p1 = geom.field_to_world_xy(geom.project_ground_point("cam1", points_by_cam["cam1"][pid]))
        p2 = geom.field_to_world_xy(geom.project_ground_point("cam2", points_by_cam["cam2"][pid]))
        disagrees.append((pid, float(np.linalg.norm(np.array(p1) - np.array(p2)))))
    med_d = float(np.median([d for _, d in disagrees])) if disagrees else 0.0
    max_pid, max_d = max(disagrees, key=lambda x: x[1]) if disagrees else ("-", 0.0)

    c1_med, c1_max, c1_n = per_cam_stats["cam1"]
    c2_med, c2_max, c2_n = per_cam_stats["cam2"]
    summary_text = (
        f"CAM1 ({c1_n} zemin nokta): med={c1_med:.1f} px, max={c1_max:.1f} px\n"
        f"CAM2 ({c2_n} zemin nokta): med={c2_med:.1f} px, max={c2_max:.1f} px\n"
        f"İki kamera zemin farkı ({len(common)} ortak):\n"
        f"  medyan = {med_d:.3f} m  |  max = {max_d:.3f} m (P{max_pid})"
    )
    return new_cal, lines, point_errors, summary_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cam1-time", type=float, default=1504.411)
    parser.add_argument("--cam2-time", type=float, default=1504.391)
    parser.add_argument("--cam1-video", type=Path,
                        default=Path("data/input_videos/legacy_4k/full_match_cam1.mp4"))
    parser.add_argument("--cam2-video", type=Path,
                        default=Path("data/input_videos/legacy_4k/full_match_cam2.mp4"))
    parser.add_argument("--calibration", type=Path,
                        default=Path("assets/calibration/legacy_reference/cameras.json"))
    parser.add_argument("--keypoints", type=Path,
                        default=Path("assets/calibration/legacy_reference/keypoints.jsonl"))
    parser.add_argument("--scene", type=Path,
                        default=Path("assets/scenes/futsal_final_v1/scene.json"))
    parser.add_argument("--save-dir", type=Path,
                        default=Path("assets/calibration/adjusted"))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("4K kareler okunuyor...")
    img_bytes = {
        "cam1": _extract_jpeg(args.cam1_video, args.cam1_time),
        "cam2": _extract_jpeg(args.cam2_video, args.cam2_time),
    }
    base_cal = json.loads(args.calibration.read_text())
    kp_raw = json.loads(args.keypoints.read_text())
    scene = json.loads(args.scene.read_text())

    init_points = {
        "cam1": {k: [float(v[0]), float(v[1])] for k, v in kp_raw["points_image_cam1"].items()},
        "cam2": {k: [float(v[0]), float(v[1])] for k, v in kp_raw["points_image_cam2"].items()},
    }
    old_lines = {
        cam: _project_edges_from_camera(
            np.asarray(base_cal["cameras"][cam]["K"], float),
            np.asarray(base_cal["cameras"][cam]["dist"], float),
            np.asarray(base_cal["cameras"][cam]["world_to_cam"], float),
            scene,
        )
        for cam in ("cam1", "cam2")
    }
    ground_ids = sorted(set(scene["field_points"].keys()) & REAL_LANDMARK_IDS, key=int)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send_json(self, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/init":
                self._send_json({
                    "points": init_points,
                    "ground_ids": ground_ids,
                    "old_lines": old_lines,
                })
            elif self.path in ("/image/cam1.jpg", "/image/cam2.jpg"):
                cam = "cam1" if "cam1" in self.path else "cam2"
                body = img_bytes[cam]
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            pts = payload["points"]
            new_cal, lines, point_errors, summary_text = _solve_cameras(base_cal, scene, pts)
            if self.path == "/api/solve":
                self._send_json({
                    "lines": lines,
                    "point_errors": point_errors,
                    "summary_text": summary_text,
                })
            elif self.path == "/api/save":
                args.save_dir.mkdir(parents=True, exist_ok=True)
                kp_out = dict(kp_raw)
                kp_out["points_image_cam1"] = pts["cam1"]
                kp_out["points_image_cam2"] = pts["cam2"]
                (args.save_dir / "keypoints.jsonl").write_text(json.dumps(kp_out) + "\n")
                (args.save_dir / "cameras.json").write_text(json.dumps(new_cal, indent=2) + "\n")
                print(f"\nKaydedildi -> {args.save_dir}\n{summary_text}\n")
                self._send_json({
                    "lines": lines,
                    "point_errors": point_errors,
                    "summary_text": summary_text,
                    "saved_dir": str(args.save_dir),
                })
            else:
                self.send_response(404)
                self.end_headers()

    url = f"http://127.0.0.1:{args.port}"
    print(f"Keypoint & Kalibrasyon uygulaması çalışıyor: {url}")
    print("Kapatmak için Ctrl+C")
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatıldı.")


if __name__ == "__main__":
    main()
