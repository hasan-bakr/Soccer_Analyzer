"""Synthetic tests for schema, stratified crop selection, 3-round VLM resolver, teams/GK, and Re-ID."""

from pathlib import Path
import numpy as np

from soccer_analyzer.analytics.identity_vlm import (
    ProgressiveIdentityResolver,
    VLMIdentityAnswer,
    parse_vlm_identity_json,
)
from soccer_analyzer.analytics.teams import (
    assign_goalkeepers,
    classify_teams,
    merge_fragmented_tracks,
    split_team_swaps,
)
from soccer_analyzer.match_pipeline.appearance import (
    CropObservation,
    select_stratified_crops,
)
from soccer_analyzer.match_pipeline.schema import (
    BallFrame,
    GoalPlane,
    MatchBundle,
    PitchGeometry,
    PlayerTrack,
    load_pitch_geometry,
)


def _synthetic_pitch() -> PitchGeometry:
    return PitchGeometry(
        x_bounds=(0.0, 42.2),
        y_bounds=(0.0, 23.3),
        wall_x_bounds=(-1.6, 43.3),
        wall_y_bounds=(-0.9, 24.4),
        halfway_x=21.1,
        left_penalty_x_max=7.0,
        right_penalty_x_min=35.2,
        penalty_y_bounds=(5.8, 17.6),
        left_goal=GoalPlane("left", 0.1, 9.5, 14.0, 2.15, -1.0),
        right_goal=GoalPlane("right", 42.1, 9.5, 14.0, 2.12, 1.0),
    )


def _make_track(gid: int, xs, ys, *, start_f: int = 0, fps: float = 25.0, **kwargs) -> PlayerTrack:
    frames = []
    for k, (x, y) in enumerate(zip(xs, ys)):
        fidx = start_f + k
        frames.append([float(fidx), fidx / fps, float(x), float(y), 0.0, 0.0])
    return PlayerTrack(global_id=gid, frames=frames, **kwargs)


def test_load_pitch_geometry_from_calibrated_scene():
    scene = Path("assets/scenes/futsal_final_v1/scene.json")
    pitch = load_pitch_geometry(scene)
    assert 20.5 <= pitch.halfway_x <= 21.6
    assert pitch.left_goal.x_mean < 0.5
    assert pitch.right_goal.x_mean > 41.5
    assert 2.0 <= pitch.left_goal.z_max <= 2.3
    assert 2.0 <= pitch.right_goal.z_max <= 2.3


def test_parse_vlm_identity_json_robust():
    raw = '```json\n{"wearing_gloves": true, "jersey_number": "05", "bib_color": "Light Blue"}\n```'
    ans = parse_vlm_identity_json(raw)
    assert ans.wearing_gloves is True
    assert ans.jersey_number == "5"
    assert ans.bib_color == "light blue"

    bad = parse_vlm_identity_json('{"wearing_gloves": false, "jersey_number": "0", "bib_color": "none"}')
    assert bad.wearing_gloves is False
    assert bad.jersey_number is None
    assert bad.bib_color is None


def test_select_stratified_crops_spreads_and_excludes():
    obs = [
        CropObservation(
            frame_idx=f,
            timestamp_s=f / 25.0,
            camera_id="cam1",
            box_xyxy=(0.0, 0.0, 80.0, 240.0),
            box_height_px=240.0,
            sharpness=150.0,
            ball_to_goal_m=5.0 if f in (100, 300, 500, 700) else 25.0,
        )
        for f in range(0, 800, 20)
    ]
    r1 = select_stratified_crops(obs, num_crops=4, min_frame_gap=25)
    assert len(r1) == 4
    # Must span the timeline rather than clustering consecutively
    assert r1[-1].frame_idx - r1[0].frame_idx >= 400

    # Round 2 with goal-action preference must pick the ball-near-goal moments and exclude r1
    excl = {o.frame_idx for o in r1}
    r2 = select_stratified_crops(obs, num_crops=4, exclude_frames=excl, min_frame_gap=25, prefer_goal_action=True)
    assert all(o.frame_idx not in excl for o in r2)
    assert any(o.ball_to_goal_m == 5.0 for o in r2)


def test_progressive_vlm_resolver_locks_resolved_and_finds_gk_in_round_2():
    pitch = _synthetic_pitch()
    players = {
        1: _make_track(1, [1.5] * 60, [11.5] * 60),    # Left GK (resolved in round 1)
        2: _make_track(2, [40.5] * 60, [11.5] * 60),   # Right GK (gloves only visible in round 2 goal-action)
        3: _make_track(3, [15.0] * 60, [10.0] * 60),   # Outfield #8 (resolved in round 1 -> locked!)
        4: _make_track(4, [25.0] * 60, [14.0] * 60),   # Outfield with blank shirt (hits max_rounds=3)
    }
    obs_by_track = {
        gid: [
            CropObservation(
                frame_idx=f,
                timestamp_s=f / 25.0,
                camera_id="cam1",
                box_xyxy=(0.0, 0.0, 80.0, 250.0),
                box_height_px=250.0,
                sharpness=120.0,
                ball_to_goal_m=6.0 if (gid == 2 and f >= 300) else 20.0,
            )
            for f in range(0, 600, 30)
        ]
        for gid in players
    }

    calls: dict[int, int] = {gid: 0 for gid in players}

    class MockVLM:
        def query_player(self, track_id: int, crops: list):
            calls[track_id] += 1
            if track_id == 1:
                return VLMIdentityAnswer(wearing_gloves=True, jersey_number="5", bib_color="light blue")
            if track_id == 2:
                # Round 1: side profile -> no gloves/num; Round 2 (goal action): gloves visible!
                if calls[track_id] >= 2 and all(obs.ball_to_goal_m == 6.0 for obs in crops):
                    return VLMIdentityAnswer(wearing_gloves=True, jersey_number="1", bib_color="red")
                return VLMIdentityAnswer(wearing_gloves=False, jersey_number=None, bib_color="red")
            if track_id == 3:
                return VLMIdentityAnswer(wearing_gloves=False, jersey_number="8", bib_color="red")
            # Track 4: blank shirt, never gets a number
            return VLMIdentityAnswer(wearing_gloves=False, jersey_number=None, bib_color="light blue")

    resolver = ProgressiveIdentityResolver(MockVLM(), max_rounds=3, crops_per_round=3, min_frame_gap=20)
    audit = resolver.resolve(players, obs_by_track, lambda obs: obs, pitch)

    assert audit.rounds_run == 3
    # Track 3 was locked in Round 1 and must NOT be re-queried!
    assert calls[3] == 1
    # Track 1 had gloves + number + color in Round 1 -> locked, never re-queried!
    assert calls[1] == 1
    # Track 2 got re-queried in Round 2 (goal-action crops) -> found gloves & #1 -> locked!
    assert calls[2] == 2
    assert players[2].glove_votes == 1
    assert players[2].jersey_number == "1"
    # Track 4 capped cleanly at max_rounds=3
    assert calls[4] == 3
    assert players[4].jersey_number is None


def test_team_clustering_siglip_and_glove_first_gk():
    pitch = _synthetic_pitch()
    e_blue = [1.0, 0.0, 0.0, 0.0]
    e_red = [0.0, 1.0, 0.0, 0.0]

    # Defender 5 sits near left box too, but Track 1 has glove_votes=1 -> must win gk_left!
    players = {
        1: _make_track(1, [2.0] * 40, [11.5] * 40, embedding=e_blue, glove_votes=1),
        5: _make_track(5, [1.5] * 40, [11.0] * 40, embedding=e_blue, glove_votes=0),
        2: _make_track(2, [40.8] * 40, [11.6] * 40, embedding=e_red, glove_votes=0),  # spatial fallback gk_right
        3: _make_track(3, [14.0] * 40, [8.0] * 40, embedding=e_blue),
        4: _make_track(4, [28.0] * 40, [15.0] * 40, embedding=e_red),
    }

    info = classify_teams(players, pitch, min_gk_frames=20)
    assert info["method"] == "siglip"
    assert info["goalkeepers"]["gk_left"] == 1
    assert info["goalkeepers"]["gk_right"] == 2
    assert players[1].is_goalkeeper is True
    assert players[5].is_goalkeeper is False
    assert players[2].is_goalkeeper is True
    assert players[1].team_id == players[3].team_id
    assert players[2].team_id == players[4].team_id
    assert players[3].team_id != players[4].team_id


def test_merge_fragmented_tracks_and_bundle_roundtrip(tmp_path: Path):
    e1 = [0.98, 0.10, 0.0]
    e2 = [0.10, 0.98, 0.0]
    players = {
        1: _make_track(1, [10.0, 10.2, 10.4], [10.0, 10.0, 10.0], start_f=0, team_id="team_a", jersey_number="8", embedding=e1),
        2: _make_track(2, [11.0, 11.2, 11.4], [10.1, 10.1, 10.1], start_f=15, team_id="team_a", jersey_number="8", embedding=e1),
        3: _make_track(3, [11.1, 11.3, 11.5], [10.2, 10.2, 10.2], start_f=15, team_id="team_b", jersey_number="9", embedding=e2),
    }
    merged = merge_fragmented_tracks(players)
    assert len(merged) == 2
    assert len(merged[1].frames) == 6
    assert 3 in merged

    bundle = MatchBundle(
        metadata={"match_id": "synth"},
        players=merged,
        ball=[BallFrame(frame_idx=0, timestamp_s=0.0, x=21.0, y=11.5, z=0.0, vx=0.0, vy=0.0, vz=0.0, mode="ground", speed_mps=0.0)],
    )
    out = tmp_path / "match_data.json"
    bundle.save(out)
    loaded = MatchBundle.load(out)
    assert loaded.metadata["match_id"] == "synth"
    assert loaded.players[1].jersey_number == "8"
    assert len(loaded.players[1].frames) == 6


def test_split_team_swaps_unswaps_crossing_tracks():
    # Track 4 starts on BLUE (f=0..99, P(A)~0.95) and swaps onto RED (f=100..299, P(A)~0.05)
    # Track 7 stays pure BLUE throughout (must NOT be split)
    players = {
        4: _make_track(4, [10.0] * 300, [10.0] * 300),
        7: _make_track(7, [20.0] * 300, [12.0] * 300),
    }
    e_a = np.array([1.0, 0.0, 0.0], dtype=float)
    e_b = np.array([0.0, 1.0, 0.0], dtype=float)
    per_crop = {
        4: [
            (20, 0.95, e_a),
            (60, 0.92, e_a),
            (140, 0.06, e_b),
            (200, 0.04, e_b),
            (260, 0.05, e_b),
        ],
        7: [
            (20, 0.91, e_a),
            (100, 0.88, e_a),
            (180, 0.45, e_a),  # single ambiguous shadow frame must NOT cause a split!
            (260, 0.93, e_a),
        ],
    }
    split_p, split_probs = split_team_swaps(players, per_crop, min_segment_frames=20)
    # Track 4 split into 2 pure sub-tracks (BLUE first half, RED second half); Track 7 stayed 1 track
    assert len(split_p) == 3
    assert len(split_p[7].frames) == 300
    assert split_probs[7][0] > 0.75

    sub_ids = [gid for gid in split_p if gid != 7]
    sub_ids.sort(key=lambda g: split_p[g].start_frame)
    first_half, second_half = sub_ids[0], sub_ids[1]
    assert split_p[first_half].start_frame == 0
    assert split_p[first_half].end_frame < 140
    assert split_probs[first_half][0] > 0.90  # Pure BLUE!
    assert split_p[second_half].start_frame >= 60
    assert split_p[second_half].end_frame == 299
    assert split_probs[second_half][0] < 0.10  # Pure RED!


def test_merge_fragmented_tracks_rejects_long_gap_and_cone_mismatch():
    """Dead track from 13s ago or cone-compressed opposite-team fragment must NOT merge."""
    # 4 tracks with SigLIP-like cone-compressed embeddings (96% shared background)
    def _u(v):
        a = np.asarray(v, dtype=float)
        return (a / np.linalg.norm(a)).tolist()

    # Track 8 (RED #3) ends at F1562 (62.48s)
    t8 = PlayerTrack(
        global_id=8, team_id="team_b", jersey_number="3",
        frames=[[f, f / 25.0, 15.0, 8.0, 0.0, 0.0] for f in range(1500, 1563)],
        embedding=_u([0.96, 0.28, 0.0, 0.0]),
    )
    # Fragment 99 (unlabeled BLUE #6 fragment) starts at F1890 (75.60s) -> 13.12s gap!
    t99_long = PlayerTrack(
        global_id=99, team_id="unknown", jersey_number=None,
        frames=[[f, f / 25.0, 5.2, 5.7, 0.0, 0.0] for f in range(1890, 1922)],
        embedding=_u([0.96, -0.28, 0.0, 0.0]),
    )
    # Even a short 1.0s gap with opposite-team cone-compressed embedding must NOT merge
    t98_short_diff = PlayerTrack(
        global_id=98, team_id="unknown", jersey_number=None,
        frames=[[f, f / 25.0, 15.5, 8.2, 0.0, 0.0] for f in range(1588, 1615)],
        embedding=_u([0.96, -0.28, 0.0, 0.0]),
    )
    # Extra background players so bg_mean is active (>= 4 tracks)
    t1 = PlayerTrack(
        global_id=1, team_id="team_a", jersey_number="4",
        frames=[[f, f / 25.0, 25.0, 15.0, 0.0, 0.0] for f in range(1500, 1950)],
        embedding=_u([0.96, -0.26, 0.05, 0.0]),
    )
    t2 = PlayerTrack(
        global_id=2, team_id="team_b", jersey_number="8",
        frames=[[f, f / 25.0, 22.0, 12.0, 0.0, 0.0] for f in range(1500, 1950)],
        embedding=_u([0.96, 0.26, -0.05, 0.0]),
    )

    out = merge_fragmented_tracks({8: t8, 99: t99_long, 98: t98_short_diff, 1: t1, 2: t2})
    assert 8 in out
    assert 99 in out
    assert 98 in out
    assert out[8].end_frame == 1562


