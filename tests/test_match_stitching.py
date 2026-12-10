"""Synthetic tests for 5-min chunking, ±10s overlap stitching, crossing split, and monocular shot recovery."""

from pathlib import Path
import numpy as np

from soccer_analyzer.analytics.teams import split_team_swaps
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.match_pipeline import (
    BallFrame,
    MatchBundle,
    PlayerTrack,
    plan_chunks,
    stitch_match_chunks,
)
from soccer_analyzer.unified import _apply_monocular_shot_recovery


def test_plan_chunks_5min_overlap_60min_match():
    specs = plan_chunks(3600.0, chunk_s=300.0, overlap_s=10.0, fps=25.0)
    assert len(specs) == 12
    assert specs[0].start_s == 0.0 and specs[0].end_s == 310.0
    assert specs[1].start_s == 290.0 and specs[1].end_s == 610.0
    assert specs[-1].core_end_s == 3600.0 and specs[-1].end_s == 3600.0
    # Consecutive chunks have 20s overlap
    assert specs[0].end_s - specs[1].start_s == 20.0


def test_stitch_match_chunks_seamless_ids_and_ball_seam():
    # Two 60s chunks with ±10s overlap -> chunk 0: [0..70s] (0..1750), chunk 1: [50..120s] (1250..3000)
    # Seam at 60s = frame 1500
    specs = plan_chunks(120.0, chunk_s=60.0, overlap_s=10.0, fps=25.0)
    assert len(specs) == 2

    def _build_chunk(spec, id_offset: int, pos_jitter: float):
        # Local coordinates (0 .. n_frames-1) to test automatic global shifting!
        players = {}
        for k, (x0, y0, team, num) in enumerate(((10.0, 8.0, "team_a", "7"), (28.0, 14.0, "team_b", "8"))):
            gid = k + 1 + id_offset
            frames = []
            for lf in range(spec.n_frames):
                gf = spec.start_frame + lf
                t_g = gf / 25.0
                # Smooth linear motion across the seam
                x = x0 + 0.05 * t_g + pos_jitter
                y = y0 + 0.02 * t_g
                frames.append([float(lf), lf / 25.0, x, y, 0.05, 0.02])
            players[gid] = PlayerTrack(
                global_id=gid,
                frames=frames,
                team_id=team,
                jersey_number=num,
                label=f"#{num}",
                embedding=[1.0, 0.0] if team == "team_a" else [0.0, 1.0],
            )
        ball = []
        for lf in range(spec.n_frames):
            gf = spec.start_frame + lf
            t_g = gf / 25.0
            ball.append(BallFrame(
                frame_idx=lf,
                timestamp_s=lf / 25.0,
                x=15.0 + 0.1 * t_g + pos_jitter,
                y=11.0,
                z=0.0,
                vx=0.1, vy=0.0, vz=0.0,
                mode="ground",
                speed_mps=0.1,
            ))
        return MatchBundle(metadata={"match_id": "synth_2gpu"}, players=players, ball=ball)

    b0 = _build_chunk(specs[0], id_offset=0, pos_jitter=0.0)
    b1 = _build_chunk(specs[1], id_offset=100, pos_jitter=0.12)  # completely different local IDs + 12cm drift

    stitched = stitch_match_chunks([b0, b1], specs)
    # Must merge into exactly 2 seamless full-match tracks (no duplicate IDs at the seam!)
    assert len(stitched.players) == 2
    assert len(stitched.ball) == 3000
    for tr in stitched.players.values():
        assert len(tr.frames) == 3000
        # Verify zero jump at seam (frame 1500)
        p_before = np.array(tr.frames[1499][2:4])
        p_after = np.array(tr.frames[1500][2:4])
        assert float(np.linalg.norm(p_after - p_before)) < 0.05

    # Verify smooth ball transition across seam
    b_before = stitched.ball[1499]
    b_after = stitched.ball[1500]
    assert abs(b_after.x - b_before.x) < 0.05


def test_split_team_swaps_snaps_to_exact_crossing_frame():
    # Track 1 and Track 2 cross at EXACTLY frame 82 (dist = 0.1m), while crops are at f=40 and f=160
    # Midpoint would be 100, but exact crossing snap must split at frame 82!
    f1, f2 = [], []
    for f in range(200):
        # Track 1 moves from y=8 -> y=12; Track 2 moves from y=12 -> y=8; cross at f=82
        y1 = 10.0 + 0.05 * (f - 82)
        y2 = 10.0 - 0.05 * (f - 82)
        f1.append([float(f), f / 25.0, 20.0, y1, 0.0, 1.25])
        f2.append([float(f), f / 25.0, 20.0, y2, 0.0, -1.25])

    players = {
        1: PlayerTrack(global_id=1, frames=f1),
        2: PlayerTrack(global_id=2, frames=f2),
    }
    e_a = np.array([1.0, 0.0])
    e_b = np.array([0.0, 1.0])
    per_crop = {
        1: [(20, 0.95, e_a), (40, 0.94, e_a), (160, 0.05, e_b), (180, 0.04, e_b)],
        2: [(20, 0.05, e_b), (40, 0.06, e_b), (160, 0.94, e_a), (180, 0.95, e_a)],
    }
    split_p, _ = split_team_swaps(players, per_crop, min_segment_frames=20)
    assert len(split_p) == 4
    # First sub-track of track 1 must end right at frame 81 (split at exact crossing frame 82!)
    assert split_p[1].end_frame == 81


def test_monocular_shot_recovery_fills_single_camera_gap():
    geom = CameraGeometry.load(Path("assets/calibration/adjusted/cameras.json"))
    # Synthetic 10-frame sequence: f=0 tracked, f=1..7 missing with high-conf cam1-only shot, f=8..9 tracked
    pts_xyz = [(35.0 + 0.6 * k, 11.5, 0.0) for k in range(10)]
    frames = []
    merged = []
    for k, xyz in enumerate(pts_xyz):
        uv = geom.reproject_point("cam1", np.array([xyz[0], xyz[1], 0.0]))
        frames.append({
            "timestamp_s": k / 25.0,
            "observations": [{"camera_id": "cam1", "pixel_xy": [float(uv[0]), float(uv[1])], "confidence": 0.78}],
        })
        if k in (0, 8, 9):
            merged.append({
                "timestamp_s": k / 25.0,
                "xyz_m": list(xyz),
                "velocity_mps": [15.0, 0.0, 0.0],
                "mode": "ground",
                "real_observation": True,
                "offline_applied": False,
                "offline": None,
            })
        elif k in (1, 2, 3):
            # Simulate stale UKF coasting stuck at the shooter's foot (real_observation=False)
            merged.append({
                "timestamp_s": k / 25.0,
                "xyz_m": [35.0 + 0.05 * k, 11.5, 0.0],
                "velocity_mps": [1.25, 0.0, 0.0],
                "mode": "ground",
                "real_observation": False,
                "offline_applied": False,
                "offline": None,
            })
        else:
            merged.append({
                "timestamp_s": k / 25.0,
                "xyz_m": None,
                "velocity_mps": None,
                "mode": "missing",
                "real_observation": False,
                "offline_applied": False,
                "offline": None,
            })

    rec = _apply_monocular_shot_recovery(geom, merged, frames, (-1.6, 43.3), (-0.9, 24.4))
    assert rec == 7
    assert merged[4]["offline_applied"] is True
    assert merged[4]["offline"]["source"] == "monocular_shot_recovery"
    assert abs(merged[4]["offline"]["smoothed_x"][0] - pts_xyz[4][0]) < 0.25
    assert merged[4]["offline"]["smoothed_x"][3] > 10.0  # recovers forward shot velocity!
