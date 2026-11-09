import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF

def project(cam,p):
    x,y,h=p;depth=30+y
    return np.array([1200*(x-(0 if cam=='cam1' else 30))/depth,800-1200*h/depth])
def truth(t):return np.array([12+3*t,10+2*t,2+5*t-4.905*t*t])
def observations(t,cams):return [dict(camera_id=c,pixel_xy=project(c,truth(t)).tolist(),confidence=.95) for c in cams]
class UKFTests(unittest.TestCase):
 def test_ballistic_monocular_continuation(self):
    tr=Ball3DUKF(project)
    for i in range(20):
        t=i*.04;cams=['cam1','cam2'] if i<8 else ['cam1']
        r=tr.step(t,observations(t,cams),truth(t) if i<8 else None)
    self.assertEqual(r['status'],'observed_single')
    self.assertLess(np.linalg.norm(np.array(r['xyz_m'])-truth(t)),.2)
    self.assertLess(abs(r['velocity_mps'][2]-(5-9.81*t)),.5)
    self.assertGreaterEqual(np.linalg.eigvalsh(tr.P).min(),0)
 def test_no_stereo_no_invented_depth(self):
    tr=Ball3DUKF(project)
    for i in range(20):r=tr.step(i*.04,observations(i*.04,['cam1']))
    self.assertIsNone(r['xyz_m'])
 def test_missing_predictions_expire(self):
    tr=Ball3DUKF(project)
    for i in range(8):tr.step(i*.04,observations(i*.04,['cam1','cam2']),truth(i*.04))
    r=tr.step(.4,[]);self.assertEqual(r['status'],'predicted')
    r=tr.step(1.,[]);self.assertIsNone(r['xyz_m'])
 def test_monocular_cannot_refresh_depth_forever(self):
    tr=Ball3DUKF(project)
    for i in range(8):tr.step(i*.04,observations(i*.04,['cam1','cam2']),truth(i*.04))
    for i in range(8,42):r=tr.step(i*.04,observations(i*.04,['cam1']))
    self.assertIsNone(r['xyz_m'])
 def test_single_camera_outlier_rejected(self):
    tr=Ball3DUKF(project)
    for i in range(8):tr.step(i*.04,observations(i*.04,['cam1','cam2']),truth(i*.04))
    r=tr.step(.32,[dict(camera_id='cam1',pixel_xy=[10000,10000],confidence=.99)])
    self.assertFalse(r['real_observation']);self.assertEqual(r['status'],'predicted')
 def test_ground_does_not_fall(self):
    tr=Ball3DUKF(project)
    for i in range(30):
        p=np.array([12+i*.03,10,0.]);obs=[dict(camera_id=c,pixel_xy=project(c,p),confidence=.9) for c in ['cam1','cam2']]
        r=tr.step(i*.04,obs,p)
    self.assertAlmostEqual(r['xyz_m'][2],0,places=3)
    self.assertEqual(r['mode'],'ground')
class ManeuverTests(unittest.TestCase):
 def stopped(self):
    tr=Ball3DUKF(project)
    p=np.array([12.,10.,0.])
    for i in range(25):
        obs=[dict(camera_id=c,pixel_xy=project(c,p),confidence=.95) for c in ['cam1','cam2']]
        tr.step(i*.04,obs,p)
    return tr
 def test_high_score_alone_does_not_override_motion_gate(self):
    tr=self.stopped();p=project('cam1',[12.,10.,0.])+[100,0]
    r=tr.step(1.,[dict(camera_id='cam1',pixel_xy=p,confidence=.99)])
    self.assertFalse(r['real_observation']);self.assertIsNone(r['motion_event'])
 def test_confirmed_single_view_kick_changes_velocity(self):
    tr=self.stopped();events=[]
    for i in range(1,7):
        p=np.array([12+20*i*.04,10.,0.])
        r=tr.step(.96+i*.04,[dict(camera_id='cam1',pixel_xy=project('cam1',p),confidence=.95)])
        if r['motion_event']:events.append(r['motion_event'])
    self.assertTrue(any(e['accepted'] for e in events))
    self.assertTrue(r['real_observation']);self.assertGreater(r['velocity_mps'][0],10)
    # Monocular depth remains ambiguous; verify the actual pixel measurement.
    self.assertLess(np.linalg.norm(project('cam1',r['xyz_m'])-project('cam1',p)),12.)
    self.assertGreaterEqual(np.linalg.eigvalsh(tr.P).min(),0)
 def test_low_confidence_path_cannot_trigger_maneuver(self):
    tr=self.stopped()
    for i in range(1,7):
        p=np.array([12+20*i*.04,10.,0.])
        r=tr.step(.96+i*.04,[dict(camera_id='cam1',pixel_xy=project('cam1',p),confidence=.6)])
        self.assertIsNone(r['motion_event'])
 def test_zigzag_false_positives_do_not_confirm(self):
    tr=self.stopped()
    for i,offset in enumerate([90,-90,90,-90],1):
        r=tr.step(.96+i*.04,[dict(camera_id='cam1',pixel_xy=project('cam1',[12,10,0])+[offset,0],confidence=.99)])
        self.assertIsNone(r['motion_event'])
 def test_rejected_stereo_pair_cannot_change_airborne_mode(self):
    tr=self.stopped()
    obs=[dict(camera_id='cam1',pixel_xy=[10000,10000],confidence=.99),dict(camera_id='cam2',pixel_xy=project('cam2',[12,10,0]),confidence=.9)]
    r=tr.step(1.,obs,[12,10,2.])
    self.assertEqual(r['mode'],'ground')

if __name__=='__main__':unittest.main()
