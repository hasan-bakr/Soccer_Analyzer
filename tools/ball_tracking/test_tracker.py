import json
import math
from pathlib import Path
import unittest
import numpy as np
from tracker import BallTracker, Settings, PlayerLinker, SceneCut

ROOT = Path(__file__).resolve().parents[2]

def ball(x, y=100, score=.9):
    return dict(box=[x-4, y-4, x+4, y+4], score=score)

def player(key=1, x=95):
    return dict(id=key, box=[x, 60, x+30, 125], previous_box=[x, 60, x+30, 125],
                delta=[0, 0], observed=True, age=0., score=.9)

class TrackingTests(unittest.TestCase):
    def started(self, fps=25, size=(1920,1080)):
        t = BallTracker(size)
        t.step([ball(100)], [], 1/fps)
        r = t.step([ball(100+125/fps)], [], 1/fps)
        self.assertEqual(r["status"], "measured_high")
        return t

    def test_timeouts_follow_seconds_at_25_and_50fps(self):
        for fps in (25, 50):
            t = self.started(fps)
            for _ in range(round(.2*fps)):
                self.assertEqual(t.step([], [], 1/fps)["status"], "predicted")
            self.assertFalse(t.step([], [], 1/fps)["displayed"])

    def test_fast_accelerating_ball_expands_motion_gate(self):
        t = BallTracker((1920,1080))
        for x in (100, 115, 136, 164, 200, 242, 290, 345, 408, 477):
            r = t.step([ball(x)], [], .04)
        self.assertEqual(r["status"], "measured_high")
        self.assertGreater(np.linalg.norm(t.motion_velocity), 1200)
        r = t.step([ball(1400)], [], .04)
        self.assertNotEqual(r["status"], "measured_high")

    def test_weak_ball_does_not_expand_motion_gate(self):
        t = self.started()
        velocity = t.motion_velocity.copy()
        t.step([ball(110, score=.2)], [], .04)
        np.testing.assert_array_equal(t.motion_velocity, velocity)

    def test_body_region_never_exports_exact_ball_point(self):
        t = self.started()
        r = t.step([], [player()], .04)
        self.assertEqual(r["status"], "interaction_region")
        self.assertIsNone(r["point"])
        self.assertIsNone(r["ball_box"])
        self.assertEqual(r["interaction_box"], player()["box"])
        r = t.step([ball(65, score=.117)], [player()], .04)
        self.assertEqual(r["status"], "interaction_region")
        self.assertGreater(r["weak_prefilter_rejections"], 0)

    def test_interaction_has_no_fixed_timeout(self):
        t = self.started()
        for _ in range(150):
            r = t.step([], [player()], .04)
        self.assertEqual(r["status"], "interaction_region")
        self.assertEqual(r["context_player_id"], 1)
        self.assertIsNone(r["point"])

    def test_lost_track_keeps_motion_memory(self):
        t = self.started()
        for _ in range(7):
            t.step([], [], .04)
        for _ in range(3):
            r = t.step([ball(1400)], [], .04)
            self.assertFalse(r["displayed"])
            self.assertIsNone(r["track_id"])
        t.step([ball(120)], [], .04)
        r = t.step([ball(125)], [], .04)
        self.assertEqual(r["status"], "measured_high")

    def test_interaction_rejects_remote_detection_after_long_wait(self):
        t = self.started()
        for _ in range(150):
            t.step([], [player()], .04)
        r = t.step([ball(1400)], [player()], .04)
        self.assertEqual(r["status"], "interaction_region")
        self.assertEqual(r["context_player_id"], 1)

    def test_consistent_reachable_strong_ball_releases_stale_context(self):
        t = self.started()
        for _ in range(50):
            t.step([], [player()], .04)
        r = t.step([ball(600)], [player()], .04)
        self.assertEqual(r["status"], "interaction_region")
        t.step([ball(605)], [player()], .04)
        r = t.step([ball(610)], [player()], .04)
        self.assertEqual(r["status"], "measured_high")
        self.assertIsNone(r["context_player_id"])

    def test_player_leaving_body_with_strong_ball_releases_context(self):
        t = self.started()
        t.step([], [player()], .04)
        r = t.step([ball(145)], [player()], .04)
        self.assertEqual(r["mode"], "free")
        self.assertEqual(r["status"], "measured_high")

    def test_ambiguous_players_do_not_get_assigned_possession(self):
        t = self.started()
        r = t.step([], [player(1), player(2)], .04)
        self.assertIsNone(r["context_player_id"])
        self.assertFalse(r["displayed"])

    def test_portrait_bounds_are_not_1080(self):
        t = BallTracker((1080,1920))
        t.step([ball(500,1500)], [], .04)
        t.step([ball(505,1500)], [], .04)
        r = t.step([], [], .04)
        self.assertTrue(r["displayed"])
        self.assertGreater(r["point"][1], 1080)

    def test_player_ids_survive_detection_order_change(self):
        link = PlayerLinker()
        a = dict(box=[90,60,120,130],score=.9)
        b = dict(box=[290,60,320,130],score=.9)
        link.step([a,b], .04)
        result = link.step([dict(box=[295,60,325,130],score=.9),
                            dict(box=[95,60,125,130],score=.9)], .04)
        byid={p["id"]:p for p in result}
        self.assertLess(byid[1]["box"][0], 200)
        self.assertGreater(byid[2]["box"][0], 200)

    def test_scene_cut_and_time_discontinuity(self):
        rng=np.random.default_rng(12)
        a=rng.integers(0,256,(144,256,3),dtype=np.uint8)
        cuts=SceneCut()
        self.assertFalse(cuts.step(a))
        self.assertFalse(cuts.step(a))
        self.assertTrue(cuts.step(255-a))
        t=self.started()
        self.assertEqual(t.step([],[],1.5)["status"],"lost")

    def test_invalid_settings(self):
        for cfg in (Settings(high=.1,low=.4), Settings(free_gap=float("nan")), Settings(interaction_gap=-1)):
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_kick_impulse_uses_two_strong_observations(self):
        t = BallTracker((1920,1080))
        t.step([ball(100)], [], .04)
        t.step([ball(100)], [], .04)
        first = t.step([ball(160)], [], .04)
        self.assertNotEqual(first["status"], "measured_high")
        second = t.step([ball(220)], [], .04)
        self.assertEqual(second["status"], "measured_high")
        self.assertGreater(t.motion_velocity[0], 1000)
        np.testing.assert_allclose(second["point"], [220,100])

    def test_remote_moving_false_candidate_cannot_teleport_track(self):
        t = self.started()
        t.step([ball(1400)], [], .04)
        r = t.step([ball(1450)], [], .04)
        self.assertNotEqual(r["status"], "measured_high")

    def test_player_hypothesis_does_not_overwrite_ball_motion(self):
        t = self.started()
        before = t.motion_velocity.copy()
        t.step([], [player()], .04)
        np.testing.assert_array_equal(t.motion_velocity, before)
        r = t.step([ball(130)], [player()], .04)
        self.assertEqual(r["status"], "measured_high")
        self.assertIsNone(r["context_player_id"])
        r = t.step([ball(170)], [player()], .04)
        self.assertEqual(r["status"], "measured_high")

    def test_cached_cam1_reported_failures(self):
        path = ROOT/"outputs/tracking/cam1_120s_140s_adaptive_speed/frames.jsonl"
        if not path.exists():
            self.skipTest("Optional cached clip not present")
        t = BallTracker((1920,1080))
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["scene_reset"]:
                t.reset()
            r = t.step(row["ball_candidates"], row["players"], row["delta_seconds"])
            seconds = row["source_seconds"]
            if 120.32 < seconds < 120.65 or 134.52 < seconds < 135.4:
                self.assertIn(r["status"], ("measured_high", "measured_low"), seconds)
            if 128.24 < seconds < 129.29:
                self.assertEqual(r["status"], "interaction_region", seconds)
                self.assertEqual(r["context_player_id"], 13, seconds)

    def test_cached_catch_regression(self):
        folder=ROOT/"outputs/videos"
        bp=folder/"08_cam2_90s_110s_yolo26m_v3_tracker_conf040.candidates.jsonl"
        pp=folder/"08_cam2_90s_110s_bestclean_players.jsonl"
        if not bp.exists() or not pp.exists():
            self.skipTest("Optional cached clip not present")
        balls=[json.loads(l) for l in bp.read_text().splitlines()]
        people=[json.loads(l) for l in pp.read_text().splitlines()]
        t=BallTracker((1920,1080));link=PlayerLinker()
        results=[]
        for b,p in zip(balls[:77],people[:77]):
            results.append(t.step(b["predictions"],link.step(p["players"],.04),.04))
        for index in (67,68,69,70):
            self.assertEqual(results[index]["status"],"interaction_region")
            self.assertIsNone(results[index]["point"])
        self.assertEqual(results[75]["status"],"measured_high")
        self.assertEqual(results[75]["track_id"],results[66]["track_id"])

if __name__=="__main__":
    unittest.main()
