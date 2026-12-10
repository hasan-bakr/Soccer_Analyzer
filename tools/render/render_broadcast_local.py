"""Fast local 2x2 Broadcast VFX re-renderer from saved broadcast_match_data.json + local 4K clips."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from soccer_analyzer.analytics import compute_match_metrics, detect_events, detect_offside_checks
from soccer_analyzer.ar import (
    BoardAnimationState,
    FlameParticleSystem,
    compose_broadcast_quad,
    compute_passing_lanes,
    draw_broadcast_ar_camera,
    draw_tactical_3d_panel,
    render_stats_panel,
)
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.match_pipeline import MatchBundle, load_pitch_geometry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="outputs/modal_a100_broadcast_2min/broadcast_match_data.json")
    ap.add_argument("--cam1", default="outputs/modal_a100_unified_2min/inputs/cam1.mp4")
    ap.add_argument("--cam2", default="outputs/modal_a100_unified_2min/inputs/cam2.mp4")
    ap.add_argument("--out", default="outputs/modal_a100_broadcast_2min/broadcast_vfx_2min.mp4")
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--save-keyframes", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    geom = CameraGeometry.load(ROOT / "assets/calibration/adjusted/cameras.json")
    pitch = load_pitch_geometry(ROOT / "assets/scenes/futsal_final_v1/scene.json")
    bundle = MatchBundle.load(ROOT / args.bundle)
    attack_dirs = bundle.analytics.get("attack_directions", {"team_a": 1, "team_b": -1})

    # Re-run cleaned event & offside engines locally (~0.3s)
    bundle.events = detect_events(bundle.ball, bundle.players, pitch, attack_dirs=attack_dirs)
    bundle.offside_checks = detect_offside_checks(bundle.events, bundle.ball, bundle.players, pitch, attack_dirs=attack_dirs)
    metrics = compute_match_metrics(bundle, pitch, attack_dirs=attack_dirs)
    frame_stats = metrics["frame_stats"]

    team_names = bundle.metadata.get("team_names", {"team_a": "Blue", "team_b": "Red"})
    team_a_name = str(team_names.get("team_a", "Blue")).title()
    team_b_name = str(team_names.get("team_b", "Red")).title()

    players_by_frame: dict[int, list[dict]] = defaultdict(list)
    for gid, tr in bundle.players.items():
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

    # Index shots, goals, completed passes, and VAR offsides for kinetic VFX choreography
    shot_events = [e for e in bundle.events if e.event_type == "shot"]
    goal_events = [e for e in bundle.events if e.event_type == "goal"]
    pass_events = [e for e in bundle.events if e.event_type == "pass" and e.start_xyz and e.end_xyz]
    goal_by_frame = {e.frame_idx: e for e in goal_events}

    offside_by_frame = {}
    freeze_frames: set[int] = set()
    for chk in bundle.offside_checks:
        if chk.is_offside and len(freeze_frames) < 3:
            offside_by_frame[chk.frame_idx] = chk
            freeze_frames.add(chk.frame_idx)

    # Link unattributed goals to the nearest preceding shot's scorer & speed
    def _goal_details(ge) -> dict:
        scorer = bundle.players[ge.player_id].label if ge.player_id in bundle.players else ""
        spd = float(ge.speed_kmh)
        if not scorer or spd <= 1.0:
            for se in reversed(shot_events):
                if 0 <= ge.frame_idx - se.frame_idx <= 40 and se.team_id == ge.team_id:
                    scorer = bundle.players[se.player_id].label if se.player_id in bundle.players else scorer
                    spd = max(spd, float(se.speed_kmh))
                    break
        return {
            "team_id": ge.team_id,
            "scorer": scorer or "",
            "speed_kmh": spd,
            "hit_xyz": ge.end_xyz or (42.1, 11.5, 0.0),
            "goal_side": ge.metadata.get("goal_side", "right"),
        }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kf_dir = Path(args.save_keyframes) if args.save_keyframes else None
    if kf_dir:
        kf_dir.mkdir(parents=True, exist_ok=True)

    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "1920x1080", "-r", "25", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    cap1 = cv2.VideoCapture(str(ROOT / args.cam1))
    cap2 = cv2.VideoCapture(str(ROOT / args.cam2))

    flames_c1 = FlameParticleSystem(seed=101)
    flames_c2 = FlameParticleSystem(seed=202)
    anim = BoardAnimationState(fps=25.0)
    ball_trail: deque[tuple[float, float, float]] = deque(maxlen=18)
    n_frames = min(args.max_frames, len(bundle.ball))
    pass_ptr = 0
    recent_passes: list[tuple[int, tuple[float, float], tuple[float, float], str]] = []

    print(
        f"Rendering {n_frames} frames ({len(pass_events)} clean passes, {len(shot_events)} shots, "
        f"{len(goal_events)} goals, {len(freeze_frames)} VAR freezes) -> {out_path}",
        flush=True,
    )

    for fidx in range(n_frames):
        ok1, im1 = cap1.read()
        ok2, im2 = cap2.read()
        if not (ok1 and ok2):
            break

        im1_s = cv2.resize(im1, (960, 540), interpolation=cv2.INTER_AREA)
        im2_s = cv2.resize(im2, (960, 540), interpolation=cv2.INTER_AREA)

        bf = bundle.ball[fidx]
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

        # Active Pass Kinetic Arcs on cameras (0.65s window from pass completion)
        pass_arcs = []
        for pe in pass_events:
            rec_t = float(pe.metadata.get("receive_timestamp_s", pe.timestamp_s + 0.4))
            age = ts - rec_t
            if 0.0 <= age <= 0.65:
                pass_arcs.append({
                    "start_xy": (pe.start_xyz[0], pe.start_xyz[1]),
                    "end_xy": (pe.end_xyz[0], pe.end_xyz[1]),
                    "distance_m": pe.distance_m,
                    "team_id": pe.team_id,
                    "progress": age / 0.65,
                })

        # Anime flame intensity: ignites on fast shots (>= 42 km/h) or around shot/goal events!
        spd_kmh = bf.speed_mps * 3.6
        flame = max(0.0, min(1.0, (spd_kmh - 42.0) / 28.0))
        for se in shot_events:
            if -0.12 <= (ts - se.timestamp_s) <= 1.15:
                flame = max(flame, 0.95)
        for ge in goal_events:
            if -0.40 <= (ts - ge.timestamp_s) <= 1.10:
                flame = 1.0

        # Active 3D Goal-Plane CV Flash (1.1s window from goal crossing)
        goal_flash = None
        for ge in goal_events:
            age = ts - ge.timestamp_s
            if 0.0 <= age <= 1.10:
                gd = _goal_details(ge)
                goal_flash = {**gd, "progress": age / 1.10}
                break

        fstat = frame_stats.get(fidx, {})
        g_ev = _goal_details(goal_by_frame[fidx]) if fidx in goal_by_frame else None
        anim.step(fstat, goal_event=g_ev)

        p_frame = players_by_frame.get(fidx, [])
        ochk = offside_by_frame.get(fidx)

        ar1 = draw_broadcast_ar_camera(
            im1_s, geom, "cam1", p_frame,
            ball_xyz=b_xyz, ball_speed_kmh=spd_kmh,
            ball_trail_xyz=list(ball_trail), passing_lanes=None,
            pitch_control=None, offside_check=ochk, pitch=pitch,
            coord_scale=0.25,
            flame_system=flames_c1, flame_intensity=flame,
            goal_flash=goal_flash, pass_arcs=pass_arcs,
        )
        ar2 = draw_broadcast_ar_camera(
            im2_s, geom, "cam2", p_frame,
            ball_xyz=b_xyz, ball_speed_kmh=spd_kmh,
            ball_trail_xyz=list(ball_trail), passing_lanes=None,
            pitch_control=None, offside_check=ochk, pitch=pitch,
            coord_scale=0.25,
            flame_system=flames_c2, flame_intensity=flame,
            goal_flash=goal_flash, pass_arcs=pass_arcs,
        )
        tac = draw_tactical_3d_panel(
            pitch, p_frame, ball_xyz=b_xyz,
            ball_trail_xyz=list(ball_trail),
            recent_pass_segments=active_passes,
            flame_intensity=flame,
        )
        st = render_stats_panel(
            fstat, team_a_name=team_a_name, team_b_name=team_b_name, anim_state=anim
        )
        quad = compose_broadcast_quad(ar1, ar2, tac, st, out_size=(1920, 1080))
        if kf_dir and fidx in (645, 738, 748, 760, 1347, 1383, 1800, 2094, 2289):
            cv2.imwrite(str(kf_dir / f"vfx_F{fidx:04d}.png"), quad)

        raw = quad.tobytes()
        ff.stdin.write(raw)
        if fidx in freeze_frames:
            for _ in range(49):
                ff.stdin.write(raw)
        if (fidx + 1) % 500 == 0:
            print(f"  [local render] {fidx + 1}/{n_frames} frames ({time.perf_counter() - t0:.1f}s)", flush=True)

    cap1.release()
    cap2.release()
    ff.stdin.close()
    ff.wait()
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
