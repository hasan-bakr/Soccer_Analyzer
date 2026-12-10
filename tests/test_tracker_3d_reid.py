"""Synthetic unit tests for 3D BoT-SORT / StrongSORT ReID EMA tracking in tracker_3d.py."""

import numpy as np

from soccer_analyzer.player_tracking.association import Config, View
from soccer_analyzer.player_tracking.fusion import Step
from soccer_analyzer.player_tracking.multiview import Detection3D, views_from_raw_boxes
from soccer_analyzer.player_tracking.posture import Measurement
from soccer_analyzer.player_tracking.tracker_3d import _Track3D, _pair_cost_3d, _stitch_3d_segments
from soccer_analyzer.player_tracking.filter import PlayerFilter


class _DummyGeom:
    def reproject_point(self, cam_id, xyz):
        return np.array([100.0 + xyz[0] * 10.0, 200.0 + xyz[1] * 10.0], dtype=float)


def _unit(vec):
    a = np.asarray(vec, dtype=np.float32)
    return a / np.linalg.norm(a)


def test_views_from_raw_boxes_attaches_and_fuses_embeddings():
    e1 = _unit([1.0, 0.0, 0.0, 0.0])
    e2 = _unit([0.8, 0.6, 0.0, 0.0])
    v1 = views_from_raw_boxes("cam1", 0.0, [[10, 10, 60, 160]], embeddings=[e1])[0]
    v2 = views_from_raw_boxes("cam2", 0.0, [[20, 10, 70, 160]], embeddings=[e2])[0]
    det = Detection3D(
        timestamp_s=0.0,
        xy_m=np.array([10.0, 10.0]),
        cov_m=np.eye(2) * 0.05,
        views=(v1, v2),
    )
    fused = det.fused_embedding()
    assert fused is not None
    assert abs(float(np.linalg.norm(fused)) - 1.0) < 1e-5
    assert float(np.dot(fused, e1)) > 0.9


def test_pair_cost_3d_reid_breaks_tight_crossing_ambiguity():
    geom = _DummyGeom()
    emb_a = _unit([1.0, 0.0, 0.0, 0.0])
    emb_b = _unit([0.0, 1.0, 0.0, 0.0])

    ukf = PlayerFilter(0.0, [10.0, 10.0, 0.0, 0.0, 1.75], np.eye(5) * 0.1)
    tr = _Track3D(
        global_id=1,
        ukf=ukf,
        last_seen=0.0,
        last_xy=np.array([10.0, 10.0]),
        history=[],
        ema_embedding=emb_a,
    )
    m = Measurement(None, True, False, ("u_c", "v_bot"), False)
    # Detection B is slightly closer geometrically (0.20 m) than A (0.35 m),
    # simulating a tight crossing, but has completely different ReID embedding.
    det_same = Detection3D(
        timestamp_s=0.04,
        xy_m=np.array([10.35, 10.0]),
        cov_m=np.eye(2) * 0.05,
        views=(View("cam1", 1, 0.04, (190, 100, 220, 300), m, embedding=emb_a),),
    )
    det_diff = Detection3D(
        timestamp_s=0.04,
        xy_m=np.array([10.20, 10.0]),
        cov_m=np.eye(2) * 0.05,
        views=(View("cam1", 2, 0.04, (190, 100, 220, 300), m, embedding=emb_b),),
    )
    pred_xy = np.array([10.0, 10.0])
    pred_vel = np.array([0.0, 0.0])
    pred_cov = np.eye(5) * 0.1

    cost_same = _pair_cost_3d(tr, pred_xy, pred_vel, pred_cov, det_same, geom, 0.04, max_speed_m_s=9.0, base_gate_m=0.75)
    cost_diff = _pair_cost_3d(tr, pred_xy, pred_vel, pred_cov, det_diff, geom, 0.04, max_speed_m_s=9.0, base_gate_m=0.75)
    assert cost_same < cost_diff - 0.5


def test_stitch_3d_segments_rejects_different_reid_and_merges_same():
    def _step(fidx, ts, x, y, vx=1.0, vy=0.0):
        st = np.array([x, y, vx, vy, 1.75], dtype=float)
        return Step(fidx, ts, True, st, np.eye(5) * 0.1, None, None, None, None)

    emb_a = _unit([1.0, 0.0, 0.0, 0.0])
    emb_b = _unit([0.0, 1.0, 0.0, 0.0])

    confirmed = {
        (1, 0): [_step(0, 0.0, 10.0, 10.0), _step(10, 0.4, 10.4, 10.0)],
        (2, 20): [_step(20, 0.8, 10.8, 10.0), _step(30, 1.2, 11.2, 10.0)],
    }

    # Different embeddings -> must NOT merge even though velocity extrapolates perfectly!
    stitched_diff, remap_diff = _stitch_3d_segments(
        confirmed, segment_embeddings={(1, 0): emb_a, (2, 20): emb_b},
    )
    assert remap_diff[1] != remap_diff[2]

    # Matching embeddings -> MUST merge into one canonical global_id!
    stitched_same, remap_same = _stitch_3d_segments(
        confirmed, segment_embeddings={(1, 0): emb_a, (2, 20): _unit([0.98, 0.15, 0.0, 0.0])},
    )
    assert remap_same[1] == remap_same[2]


def test_background_mean_centering_expands_cone_compressed_embeddings():
    from soccer_analyzer.player_tracking.tracker_3d import _cosine_distance

    # Simulate SigLIP-like cone where 95% of energy is shared green-pitch background
    bg = _unit([1.0, 0.0, 0.0, 0.0])
    player_a1 = _unit([0.96, 0.28, 0.0, 0.0])
    player_a2 = _unit([0.96, 0.26, 0.05, 0.0])
    player_b = _unit([0.96, -0.28, 0.0, 0.0])

    # Raw cosine distance is tiny even between opposite players
    raw_diff = _cosine_distance(player_a1, player_b)
    assert raw_diff < 0.10

    # Background mean-centering expands separation cleanly without any hardcoded rules
    cen_same = _cosine_distance(player_a1, player_a2, bg_mean=bg)
    cen_diff = _cosine_distance(player_a1, player_b, bg_mean=bg)
    assert cen_same < 0.05
    assert cen_diff > 0.90


def test_overlapping_dirty_embedding_does_not_hard_reject_track():
    """When all views of a detection overlap another box, ReID must not hard-reject its own track."""
    emb_blue = _unit([1.0, 0.0, 0.0, 0.0])
    emb_red_mixed = _unit([0.0, 1.0, 0.0, 0.0])  # cos_dist=0.50 (or >0.52 if opposite)
    emb_opposite = _unit([-1.0, 0.0, 0.0, 0.0])  # cos_dist=1.0 > 0.52

    tr = _Track3D(
        global_id=4,
        ukf=None,  # type: ignore[arg-type]
        last_seen=0.0,
        last_xy=np.array([5.2, 7.7]),
        history=[],
        ema_embedding=emb_blue,
    )
    m = Measurement(None, True, False, ("u_c", "v_bot"), False)
    # All views overlapping -> must NOT hard-reject, but still softly prefer matching appearance
    v_occ1 = View("cam1", 1, 0.04, (100, 100, 140, 220), m, overlaps=True, embedding=emb_opposite)
    v_occ2 = View("cam2", 1, 0.04, (200, 100, 240, 220), m, overlaps=True, embedding=emb_red_mixed)
    det_occ = Detection3D(0.04, np.array([5.2, 7.3]), np.eye(2) * 0.04, (v_occ1, v_occ2))
    v_occ_same = View("cam1", 3, 0.04, (100, 100, 140, 220), m, overlaps=True, embedding=emb_blue)
    det_occ_same = Detection3D(0.04, np.array([5.2, 7.3]), np.eye(2) * 0.04, (v_occ_same,))
    assert not det_occ.has_clean_embedding
    assert det_occ.fused_embedding(clean_only=True) is None
    cost_occ = _pair_cost_3d(
        tr, np.array([5.2, 7.6]), np.array([0.0, -2.0]), np.eye(5) * 0.04,
        det_occ, _DummyGeom(), 0.04, max_speed_m_s=9.0, base_gate_m=0.75,
        reid_weight=2.4, reid_max_cos_dist=0.52,
    )
    cost_occ_same = _pair_cost_3d(
        tr, np.array([5.2, 7.6]), np.array([0.0, -2.0]), np.eye(5) * 0.04,
        det_occ_same, _DummyGeom(), 0.04, max_speed_m_s=9.0, base_gate_m=0.75,
        reid_weight=2.4, reid_max_cos_dist=0.52,
    )
    assert np.isfinite(cost_occ)
    assert cost_occ_same < cost_occ

    # Clean view with opposite embedding -> MUST still hard-reject!
    v_clean = View("cam2", 2, 0.04, (200, 100, 240, 220), m, overlaps=False, embedding=emb_opposite)
    det_clean_wrong = Detection3D(0.04, np.array([5.2, 7.2]), np.eye(2) * 0.04, (v_occ1, v_clean))
    assert det_clean_wrong.has_clean_embedding
    cost_wrong = _pair_cost_3d(
        tr, np.array([5.2, 7.6]), np.array([0.0, -2.0]), np.eye(5) * 0.04,
        det_clean_wrong, _DummyGeom(), 0.04, max_speed_m_s=9.0, base_gate_m=0.75,
        reid_weight=2.4, reid_max_cos_dist=0.52,
    )
    assert np.isinf(cost_wrong)


def test_ghost_memory_bank_jointly_rebinds_two_occluded_players():
    """Two players vanish into an overlap and emerge swapped in position -> Hungarian re-binds both."""
    from soccer_analyzer.player_tracking.tracker_3d import GhostMemoryBank, _trim_coasting_tail

    bank = GhostMemoryBank(max_players=2, ghost_ttl_s=30.0)
    bg = _unit([1.0, 0.0, 0.0, 0.0])
    emb_blue = _unit([0.96, 0.28, 0.0, 0.0])
    emb_red = _unit([0.96, -0.28, 0.0, 0.0])

    def _make_step(f, x, y, vx=0.0, vy=0.0, accepted=True):
        return Step(f, f * 0.04, accepted, np.array([x, y, vx, vy, 1.75]), np.eye(5) * 0.05, None, None, None, None)

    # Track 1 (BLUE) and Track 2 (RED) coast for 3 frames then move to ghosts
    tr1 = _Track3D(
        1, None, 0.36, np.array([10.0, 10.0]),  # type: ignore[arg-type]
        [_make_step(9, 10.0, 10.0, 0.0, 0.0, True), _make_step(10, 10.3, 10.0, 0.0, 0.0, False)],
        ema_embedding=emb_blue, is_confirmed=True,
    )
    tr2 = _Track3D(
        2, None, 0.36, np.array([10.4, 10.0]),  # type: ignore[arg-type]
        [_make_step(9, 10.4, 10.0, 0.0, 0.0, True), _make_step(10, 10.7, 10.0, 0.0, 0.0, False)],
        ema_embedding=emb_red, is_confirmed=True,
    )
    bank.register_confirmed(1)
    bank.register_confirmed(2)
    trimmed1 = bank.move_to_ghost(tr1)
    trimmed2 = bank.move_to_ghost(tr2)
    # Trailing coasting step (frame 10) must be trimmed!
    assert trimmed1[-1].frame_index == 9
    assert trimmed2[-1].frame_index == 9
    assert len(_trim_coasting_tail(tr1.history)) == 1

    # 0.80s later (frame 29), both emerge at swapped coordinates (RED is at 10.1, BLUE is at 10.6)
    cand_red = _Track3D(
        -1, None, 1.32, np.array([10.1, 10.2]),  # type: ignore[arg-type]
        [_make_step(29 + k, 10.1, 10.2, 0.0, 0.0, True) for k in range(5)],
        hits=5, ema_embedding=_unit([0.96, -0.26, 0.04, 0.0]),
    )
    cand_blue = _Track3D(
        -2, None, 1.32, np.array([10.6, 10.2]),  # type: ignore[arg-type]
        [_make_step(29 + k, 10.6, 10.2, 0.0, 0.0, True) for k in range(5)],
        hits=5, ema_embedding=_unit([0.96, 0.26, -0.04, 0.0]),
    )

    matches = bank.match_candidates([cand_red, cand_blue], bg_mean=bg)
    assert matches[-1] == 2  # RED candidate -> RED ghost (gid=2)
    assert matches[-2] == 1  # BLUE candidate -> BLUE ghost (gid=1)


def test_track_3d_closed_world_suppresses_phantom_and_rebinds_after_gap():
    """End-to-end track_3d: max_players=2 blocks a 3rd phantom and re-binds a player after a 1.0s gap."""
    from pathlib import Path
    from soccer_analyzer.geometry import CameraGeometry
    from soccer_analyzer.player_tracking.tracker_3d import track_3d
    from soccer_analyzer.unified import DEFAULT_PLAYER_CONFIG

    geom = CameraGeometry.load(Path("tests/fixtures/synthetic_cameras.json"))
    cfg = DEFAULT_PLAYER_CONFIG
    m = Measurement(None, True, False, ("u_c", "v_bot"), False)
    emb_a = _unit([0.96, 0.28, 0.0, 0.0])
    emb_b = _unit([0.96, -0.28, 0.0, 0.0])

    def _v(cam, tid, xy, t, emb):
        foot = geom.reproject_point(cam, (xy[0], xy[1], 0.0))
        head = geom.reproject_point(cam, (xy[0], xy[1], 1.75))
        h = max(abs(float(foot[1] - head[1])), 30.0)
        w = 0.35 * h
        box = (float(foot[0] - w / 2), float(head[1]), float(foot[0] + w / 2), float(foot[1]))
        return View(cam, tid, t, box, m, embedding=emb)

    ticks = []
    for k in range(55):
        t = k * 0.04
        left, right = [], []
        # Player A present frames 0..14, VANISHES 15..34 (0.8s > max_gap_s=0.25s), returns 35..54
        if k < 15 or k >= 35:
            pa = (14.0 + 0.05 * k, 10.0)
            left.append(_v("cam1", 1, pa, t, emb_a))
            right.append(_v("cam2", 1, pa, t, emb_a))
        # Player B present all 55 frames
        pb = (22.0, 12.0)
        left.append(_v("cam1", 2, pb, t, emb_b))
        right.append(_v("cam2", 2, pb, t, emb_b))
        # Phantom 3rd person appears frames 8..13 while BOTH A and B are active -> must be suppressed!
        if 8 <= k <= 13:
            pc = (18.0, 6.0)
            left.append(_v("cam1", 3, pc, t, _unit([0.96, 0.0, 0.28, 0.0])))
            right.append(_v("cam2", 3, pc, t, _unit([0.96, 0.0, 0.28, 0.0])))
        ticks.append((left, right))

    tracks = track_3d(geom, ticks, cfg, max_players=2)
    unique_gids = {gid for gid, _ in tracks}
    # Closed-world: ONLY 2 global IDs total (no 3rd phantom, and Player A re-bound to its original ID!)
    assert len(unique_gids) == 2
    by_gid: dict[int, list[Step]] = {}
    for (gid, _), hist in tracks.items():
        by_gid.setdefault(gid, []).extend(hist)
    counts = sorted(len(h) for h in by_gid.values())
    assert counts[1] == 55          # Player B full 55 frames
    assert counts[0] == 35          # Player A: 15 + 20 = 35 frames under ONE global_id!



