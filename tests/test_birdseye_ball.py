import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soccer_analyzer.tracking.ball_2d_kalman import BirdseyeBallTracker

def obs(cam,x,y=5,confidence=.9):return dict(camera_id=cam,xy_m=[x,y],confidence=confidence)
class BirdseyeTests(unittest.TestCase):
 def test_single_camera_updates_continue_without_timeout(self):
  tr=BirdseyeBallTracker()
  for i in range(100):r=tr.step(i*.04,[obs('cam2',10)])
  self.assertTrue(r['real_observation']);self.assertIsNotNone(r['xy_m']);self.assertEqual(r['gap_since_real_observation_s'],0)
  self.assertEqual(r['mode'],'stationary');self.assertLess(r['speed_mps'],.1)
 def test_predictions_do_not_refresh_last_measurement(self):
  tr=BirdseyeBallTracker();tr.step(0,[obs('cam1',10)]);r=tr.step(.2,[])
  self.assertEqual(r['status'],'predicted');self.assertFalse(r['real_observation'])
  r=tr.step(.8,[]);self.assertEqual(r['status'],'missing');self.assertIsNone(r['xy_m']);self.assertAlmostEqual(r['gap_since_real_observation_s'],.8)
 def test_camera_switch_keeps_velocity(self):
  tr=BirdseyeBallTracker()
  for i in range(35):r=tr.step(i*.04,[obs('cam1' if i<20 else 'cam2',5+4*i*.04)])
  self.assertFalse(r['reinitialized']);self.assertLess(abs(r['velocity_mps'][0]-4),.5);self.assertLess(abs(r['xy_m'][0]-(5+4*34*.04)),.3)
 def test_both_cameras_not_treated_as_two_time_steps(self):
  tr=BirdseyeBallTracker();r=tr.step(0,[obs('cam1',10),obs('cam2',10.4)])
  self.assertEqual(r['source_camera'],'both');self.assertAlmostEqual(r['xy_m'][0],10.2);self.assertEqual(tr.real_updates,1)
 def test_far_false_positive_does_not_teleport_fresh_track(self):
  tr=BirdseyeBallTracker()
  for i in range(30):tr.step(i*.04,[obs('cam1',5)])
  for i in range(30,33):r=tr.step(i*.04,[obs('cam1',35)])
  self.assertFalse(r['real_observation']);self.assertLess(r['xy_m'][0],6)
 def test_prediction_does_not_cross_field_boundary_or_invent_bounce(self):
  tr=BirdseyeBallTracker()
  for i in range(20):tr.step(i*.04,[obs('cam1',39+i*.10,y=5)])
  for i in range(20,32):
   r=tr.step(i*.04,[])
   if r['xy_m'] is not None:self.assertLessEqual(r['xy_m'][0],42)
  self.assertGreaterEqual(tr.x[2],0);self.assertAlmostEqual(tr.x[2],0)
 def test_observation_outside_field_does_not_initialize(self):
  tr=BirdseyeBallTracker();r=tr.step(0,[obs('cam1',50)])
  self.assertIsNone(r['xy_m']);self.assertEqual(r['rejected'][0]['reason'],'projection_outside_field')
 def test_small_projection_error_is_logged_not_silently_hidden(self):
  tr=BirdseyeBallTracker();r=tr.step(0,[obs('cam1',42.1)])
  self.assertAlmostEqual(r['xy_m'][0],42);self.assertTrue(r['boundary_limited'])
 def test_goal_mouth_is_marked_unknown_depth_not_wall_bounce(self):
  tr=BirdseyeBallTracker();tr.step(0,[obs('cam1',41.9,y=11)])
  tr.x[2]=10;r=tr.step(.04,[])
  self.assertAlmostEqual(r['xy_m'][0],42)
  self.assertTrue(any(e['reason']=='goal_mouth_depth_unknown' for e in r['boundary_events']))
 def test_first_detection_after_lost_requires_confirmation(self):
  tr=BirdseyeBallTracker();tr.step(0,[obs('cam1',5)]);tr.step(.7,[])
  r=tr.step(.74,[obs('cam1',6)])
  self.assertFalse(r['real_observation']);self.assertIsNone(r['xy_m'])
  r=tr.step(.78,[obs('cam1',6.1)]);self.assertTrue(r['real_observation']);self.assertEqual(r['status'],'reacquired')
 def test_stationary_track_wakes_when_motion_begins(self):
  tr=BirdseyeBallTracker()
  for i in range(30):tr.step(i*.04,[obs('cam1',10)])
  for i in range(30,45):r=tr.step(i*.04,[obs('cam1',10+(i-29)*.25)])
  self.assertEqual(r['mode'],'moving');self.assertGreater(r['speed_mps'],2);self.assertGreater(r['xy_m'][0],13)
 def test_covariance_is_finite_positive_and_low_scores_do_not_initialize(self):
  tr=BirdseyeBallTracker();r=tr.step(0,[obs('cam1',10,confidence=.2)]);self.assertIsNone(r['xy_m'])
  for i in range(1,60):tr.step(i*.04,[obs('cam1',10+i*.05)])
  self.assertTrue(np.isfinite(tr.P).all());self.assertGreaterEqual(np.linalg.eigvalsh(tr.P).min(),-1e-10)
if __name__=='__main__':unittest.main()
