import json
from types import SimpleNamespace
import numpy as np
import pytest
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.ball_measurement_selection import subsets,selected_frames,update_conflict_evidence,epipolar_diagnostics
from soccer_analyzer.tracking.ball_segment_recovery import refit_segment


def project(cam,x):
    return 50*np.array([x[0],x[2]]) if cam=='a' else 50*np.array([x[1],x[2]])


def stream(badcam='b',shot=False):
    frames=[]
    for k in range(22):
        t=k*.04;xyz=np.array([10+.5*t,5+.2*t,0.])
        if shot:xyz=np.array([10+.5*min(t,.28),5+8*max(0,t-.28),0.])
        obs=[]
        for cam in ('a','b'):
            xy=project(cam,xyz)
            if not shot and k==8 and cam==badcam:xy=xy+[1500,700]
            obs.append(dict(camera_id=cam,pixel_xy=xy.tolist(),image_size=[3840,2160],observation_id=f'{k}:{cam}'))
        frames.append(dict(timestamp_s=t,observations=obs,conflict_id='c' if 8<=k<=15 else None,conflict_start_s=.32 if 8<=k<=15 else None))
    if shot:frames[8]['contact_event']=dict(event_id='kick',timestamp_s=.28,evidence=[])
    return frames


@pytest.mark.parametrize('badcam',['a','b'])
def test_one_outlier_does_not_destroy_slow_history(badcam):
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    frames=stream(badcam);r=e.run(frames,[10,5,0,.5,.2,0],np.eye(6)*.01)
    row=r['frames'][8]
    assert f'8:{badcam}' in row['excluded_observation_ids']
    assert len(row['used_observation_ids'])==1
    assert np.linalg.norm(np.array(row['smoothed_x'])[3:])<2
    assert np.linalg.norm(np.array(r['frames'][9]['smoothed_x'])[:3]-row['smoothed_x'][:3])<.2
    assert r['imm_history'][8]['unique_measurement_histories']>=3
    assert frames[8]['observations'][0]['observation_id']=='8:a'
    json.dumps(r,allow_nan=False)


def test_real_shot_not_suppressed_as_outlier():
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    r=e.run(stream(shot=True),[10,5,0,.5,0,0],np.eye(6)*.01)
    assert any(row.get('contact') for row in r['frames'])
    assert r['frames'][10]['smoothed_x'][4]>5
    assert len(r['frames'][10]['used_observation_ids'])==2


def test_all_options_explain_same_observation_space():
    f=stream()[0];options=list(subsets(f,True,.95))
    assert len(options)==4
    for frame,meta in options:
        assert len(meta['used_observation_ids'])+len(meta['excluded_observation_ids'])==2
        assert meta['clutter_loglik']==pytest.approx(-len(meta['excluded_observation_ids'])*np.log(3840*2160))
    assert options[-1][1]['association_logprior']<options[0][1]['association_logprior']


def test_huge_single_error_and_duplicate_do_not_fill_evidence_window():
    f=stream()[8];old=dict(badness=0.,bad_count=0,bad_since=None)
    first=update_conflict_evidence(old,f,1e12,9,.04,.16)
    assert first['bad_count']==1 and first['bad_since']==.32
    again=update_conflict_evidence(first,dict(f,timestamp_s=.6),1e12,9,.28,.16)
    assert again['bad_count']==1
    missing=update_conflict_evidence(first,dict(f,observations=[]),1e12,9,.04,.16)
    assert missing['bad_count']==1
    good=update_conflict_evidence(first,stream()[9],0,9,.04,.16)
    assert good['bad_count']==0 and good['bad_since'] is None


def test_excluded_pixels_cannot_reenter_refit():
    frames=stream();e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    r=e.run(frames,[10,5,0,.5,.2,0],np.eye(6)*.01)
    chosen=selected_frames(frames,r['frames'])
    assert all(o['observation_id']!='8:b' for o in chosen[8]['observations'])
    _,audit=refit_segment(e,frames,np.array([10,5,0,.5,.2,0]),np.eye(6)*.01,r['frames'])
    assert audit['excluded_observation_count']>=1
    assert audit['observation_factor_count']+audit['excluded_observation_count']==42
    assert audit['stereo_xyz_factor_count']==0


def test_epipolar_geometry_uses_undistorted_pixels():
    K=np.array([[1000.,0,1000],[0,1000,700],[0,0,1.]])
    a=np.eye(4);b=np.eye(4);b[0,3]=-2
    models={'a':SimpleNamespace(K=K,dist=np.zeros(5),world_to_cam=a),'b':SimpleNamespace(K=K,dist=np.zeros(5),world_to_cam=b)}
    obs=[dict(camera_id='a',pixel_xy=[1000,700]),dict(camera_id='b',pixel_xy=[800,700])]
    assert epipolar_diagnostics(models,obs)['sampson_px']<1e-9
    obs[1]['pixel_xy'][1]+=200
    d=epipolar_diagnostics(models,obs)
    assert d['normalized']>3 and not d['used_in_score']


def test_bad_final_is_provisional_not_approved_for_relative_improvement():
    from soccer_analyzer.tracking.ball_measurement_selection import trajectory_quality
    frames=stream()[:3]
    rows=[dict(smoothed_x=[10,5,0,.5,.2,0],solution_status='resolved',mode='ground') for _ in frames]
    rows[1]['smoothed_x']=[13,5,0,.5,.2,0]
    checked=trajectory_quality(project,frames,rows,2.)
    assert checked[1]['solution_status']=='provisional'
    assert 'local_position_velocity_conflict' in checked[1]['acceptance_flags']
    assert rows[1]['solution_status']=='resolved'


def test_coherent_return_recovers_real_motion_without_player_contact():
    frames=[]
    for k in range(25):
        t=k*.04;xyz=np.array([10+.5*t,5+10*max(0,t-.2),0.])
        obs=[] if 6<=k<10 else [dict(camera_id=c,pixel_xy=project(c,xyz).tolist(),image_size=[3840,2160],observation_id=f'{k}:{c}') for c in ('a','b')]
        frames.append(dict(timestamp_s=t,observations=obs,reacquisition_cameras=['a','b'] if k>=10 else [],returned_cameras=['a','b'] if k==10 else []))
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    r=e.run(frames,[10,5,0,.5,0,0],np.eye(6)*.001)
    assert any(f['transition_kind']=='measurement_reacquisition' for f in r['frames'])
    assert r['frames'][-1]['smoothed_x'][4]>8
    assert r['frames'][-1]['used_observation_ids']==['24:a','24:b']
    assert abs(r['frames'][-1]['smoothed_x'][1]-12.6)<.1


def test_isolated_camera_return_does_not_authorize_motion_recovery():
    from soccer_analyzer.tracking.ball_measurement_selection import annotate_measurements
    K=np.array([[1000.,0,1000],[0,1000,700],[0,0,1.]])
    a=np.eye(4);b=np.eye(4);b[0,3]=-2
    models={'a':SimpleNamespace(K=K,dist=np.zeros(5),world_to_cam=a),'b':SimpleNamespace(K=K,dist=np.zeros(5),world_to_cam=b)}
    frames=[]
    for k in range(10):
        obs=[dict(camera_id='a',pixel_xy=[1000+k,700])]
        if k in (0,5):obs.append(dict(camera_id='b',pixel_xy=[800,700] if k==0 else [2500,1000]))
        frames.append(dict(timestamp_s=k*.04,observations=obs))
    result=annotate_measurements(frames,models,{'a':(3840,2160),'b':(3840,2160)})
    assert 'b' in result[5]['returned_cameras']
    assert 'b' not in result[5]['reacquisition_cameras']
    assert 'observation_id' not in frames[5]['observations'][0]


@pytest.mark.parametrize('single_camera',[False,True])
def test_none_option_handles_no_valid_measurement(single_camera):
    frames=stream()
    if single_camera:
        frames[8]['observations']=[o for o in frames[8]['observations'] if o['camera_id']=='b']
    else:
        frames[8]['observations'][0]['pixel_xy']=[2500.,1000.]
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    r=e.run(frames,[10,5,0,.5,.2,0],np.eye(6)*.01)
    assert r['frames'][8]['association_family']=='NONE'
    assert r['frames'][8]['used_observation_ids']==[]
    assert np.linalg.norm(np.array(r['frames'][8]['smoothed_x'])[:3]-[10.16,5.064,0])<.2


def test_repeated_clutter_is_conditional_and_branch_local():
    from soccer_analyzer.tracking.ball_measurement_selection import correlated_clutter
    frames=stream();f=frames[0];meta=list(subsets(f))[-1][1]
    a,tracks=correlated_clutter(f,meta,{})
    original=json.dumps(tracks,sort_keys=True)
    f2=frames[1];meta2=list(subsets(f2))[-1][1]
    b,new_tracks=correlated_clutter(f2,meta2,tracks)
    assert b['clutter_loglik']>a['clutter_loglik']+2
    assert json.dumps(tracks,sort_keys=True)==original
    used=list(subsets(f2))[0][1]
    _,accepted=correlated_clutter(f2,used,tracks)
    assert accepted=={}
    late=dict(f2,timestamp_s=1.)
    c,_=correlated_clutter(late,meta2,tracks)
    assert c['clutter_loglik']==pytest.approx(a['clutter_loglik'])


def test_recovery_continuity_cannot_hide_jump_in_proposal_covariance():
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True))
    old=dict(x=np.array([10.,5,0,0,0,0]),P=np.eye(6)*.001,timestamp_s=0.,last_target_s=0.)
    candidate=dict(x=np.array([14.,5,0,0,0,0]),P=np.eye(6)*100,timestamp_s=.04)
    penalty,_=e.continuity_cost(old,candidate,.04)
    assert penalty>100
    candidate['P']=np.eye(6)*1e6
    assert e.continuity_cost(old,candidate,.04)[0]==penalty
    candidate['x']=np.array([10.8,5,0,20,0,0])
    assert e.continuity_cost(old,candidate,.04)[0]<1e-10


def test_coherent_false_return_does_not_steal_real_ball():
    frames=stream(shot=False)
    for k in range(8,12):
        t=frames[k]['timestamp_s']
        frames[k]['observations']=[dict(camera_id='b',pixel_xy=[450.,0.],image_size=[3840,2160],observation_id=f'{k}:b')]
        frames[k]['reacquisition_cameras']=['b']
        frames[k]['returned_cameras']=['b'] if k==8 else []
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    result=e.run(frames,[10,5,0,.5,.2,0],np.eye(6)*.001)
    assert all(result['frames'][k]['used_observation_ids']==[] for k in range(8,12))
    assert len(result['frames'][12]['used_observation_ids'])==2
    assert np.linalg.norm(np.array(result['frames'][12]['smoothed_x'])[:3]-[10.24,5.096,0])<.2


def test_quality_reopening_uses_raw_measurements_and_preserves_inputs():
    from soccer_analyzer.tracking.ball_segment_recovery import reassociate_quality_windows
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    frames=stream(shot=True)
    good=e.run(frames,[10,5,0,.5,0,0],np.eye(6)*.01)['frames']
    bad=json.loads(json.dumps(good))
    bad[10]['smoothed_x'][0]+=4
    bad[10]['used_observation_ids']=[]
    bad[10]['excluded_observation_ids']=['10:a','10:b']
    frozen=json.dumps(bad)
    repaired,audit=reassociate_quality_windows(e,frames,bad)
    assert any(a['accepted'] for a in audit)
    assert len(repaired[10]['used_observation_ids'])==2
    assert abs(repaired[10]['smoothed_x'][0]-good[10]['smoothed_x'][0])<.3
    assert json.dumps(bad)==frozen


def test_regional_recovery_rewinds_to_selected_measurement_before_gap():
    from soccer_analyzer.tracking.ball_segment_recovery import reassociate_quality_windows
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    frames=stream(shot=True)
    good=e.run(frames,[10,5,0,.5,0,0],np.eye(6)*.01)['frames']
    bad=json.loads(json.dumps(good))
    for k in range(6,15):
        bad[k]['used_observation_ids']=[]
        bad[k]['excluded_observation_ids']=['gap:a','gap:b']
    bad[15]['smoothed_x'][0]+=4
    repaired,audits=reassociate_quality_windows(e,frames,bad,max_windows=1,robust=True)
    assert audits and audits[0]['start']==5
    assert audits[0]['anchor_backtracked_frames']==5
    assert audits[0]['anchor_age_at_trigger_s']>=.39


def test_missing_anchor_diagnostics_do_not_spend_regional_solver_budget():
    from soccer_analyzer.tracking.ball_segment_recovery import reassociate_quality_windows
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=24,pixel_sigma=2))
    frames=stream(shot=True)
    good=e.run(frames,[10,5,0,.5,0,0],np.eye(6)*.01)['frames']
    bad=json.loads(json.dumps(good));bad[0]['smoothed_x'][0]+=4;bad[15]['smoothed_x'][0]+=4
    repaired,audits=reassociate_quality_windows(e,frames,bad,max_windows=1,robust=True)
    assert any(a.get('reason')=='no_supported_anchor_within_budget' for a in audits)
    solved=[a for a in audits if a.get('solver_attempt')]
    assert len(solved)==1 and solved[0]['solver_attempt']==1
    assert solved[0]['accepted']
