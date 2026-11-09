import numpy as np
import pytest
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM, OfflineConfig


def project(cam,x):
    # Two simple calibrated orthographic projections for numerical tests.
    return 50*np.array([x[0],x[2]]) if cam=='a' else 50*np.array([x[1],x[2]])


def data(n=24):
    rng=np.random.default_rng(4); frames=[]; truth=[]
    for k in range(n):
        t=k*.04;x=np.array([2+t,3+.3*t,0])
        cams=['a'] if 3<=k<17 else ['a','b']
        frames.append(dict(timestamp_s=t,observations=[dict(camera_id=c,pixel_xy=(project(c,x)+rng.normal(0,1,2)).tolist()) for c in cams]))
        truth.append(x)
    return frames,np.array(truth)


def test_transition_and_future_smoothing():
    engine=OfflineBallIMM(project,OfflineConfig(beam_width=6,pixel_sigma=2))
    frames,truth=data();r=engine.run(frames,[2,3,0,1,.3,0],np.eye(6)*.1)
    assert len(r['frames'])==len(frames)
    assert all(abs(sum(h['probabilities'])-1)<1e-10 for h in r['imm_history'])
    assert all(h['probabilities'][2]==0 for h in r['imm_history'])
    assert any(np.linalg.norm(np.array(f['smoothed_x'])-f['filtered_x'])>1e-6 for f in r['frames'])
    for f in r['frames']:
        assert np.linalg.eigvalsh(f['smoothed_P']).min()>0
    error=np.mean([np.linalg.norm(np.array(f['smoothed_x'])[:3]-t) for f,t in zip(r['frames'],truth)])
    assert error<.2


def test_time_and_missing():
    e=OfflineBallIMM(project,OfflineConfig(beam_width=3))
    f,_=data(8);f[4]['observations']=[]
    assert len(e.run(f,[2,3,0,1,0,0],np.eye(6))['frames'])==8
    f[4]['timestamp_s']=f[3]['timestamp_s']
    with pytest.raises(ValueError,match='increase'): e.run(f,np.zeros(6),np.eye(6))


def test_no_smoothing_across_mode_change():
    e=OfflineBallIMM(project,OfflineConfig(beam_width=6,pixel_sigma=.5))
    frames=[]
    for k in range(20):
        t=k*.04;z=0 if k<5 else max(0,4*(t-.2)-4.905*(t-.2)**2)
        x=np.array([2+t,3,z])
        frames.append(dict(timestamp_s=t,observations=[dict(camera_id=c,pixel_xy=project(c,x)) for c in ['a','b']]))
    r=e.run(frames,[2,3,0,1,0,0],np.eye(6)*.01)
    changes=[k for k,f in enumerate(r['frames']) if k and f['event_boundary']]
    assert changes
    for k in changes:
        assert np.allclose(r['frames'][k-1]['filtered_x'],r['frames'][k-1]['smoothed_x'])


def test_physical_rejection_reasons():
    e=OfflineBallIMM(project)
    f=dict(timestamp_s=.04,observations=[])
    n=e.advance(np.array([10,10,0,40,0,0.]),np.eye(6)*.001,.04,0,False,f)
    assert 'mode_speed_limit' in n['rejection_reasons']
    n=e.advance(np.array([50,10,0,0,0,0.]),np.eye(6)*.001,.04,0,False,f)
    assert 'outside_field' in n['rejection_reasons']
    n=e.advance(np.array([10,10,2,0,0,0.]),np.eye(6)*.001,.04,0,True,f)
    assert 'ground_transition_while_aloft' in n['rejection_reasons']


def test_mode_switch_not_large_impulse():
    e=OfflineBallIMM(project)
    x=np.array([10,10,0,1,0,0.]);P=np.eye(6)*.01
    _,ordinary,_=e.predict(x,P,.04,1,False,None)
    _,switched,_=e.predict(x,P,.04,1,True,None)
    assert np.max(np.diag(switched-ordinary)[3:])<1
    n=e.advance(x,P,.04,0,False,dict(timestamp_s=.04,observations=[]))
    assert n['diagnostics']['physical_valid']
    assert n['diagnostics']['speed_mps']<1
