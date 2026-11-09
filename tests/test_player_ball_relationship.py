import numpy as np
from soccer_analyzer.tracking.player_ball_relationship import update_relationship, motion_proposal
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig


def frame(k,ball=True,duplicate=False,shot=False):
    t=k*.04;b=[100+t*50,100,200+t*50,300]
    players=[dict(camera_id='a',track_id='p',bbox=b)]
    if duplicate:players.append(dict(camera_id='a',track_id='q',bbox=b))
    return dict(timestamp_s=t,players=players,observations=[dict(camera_id='a',pixel_xy=[150+t*50+(200 if shot else 0),250])] if ball else [])


def relation(n=12,duplicate=False):
    state=None
    for k in range(n):state=update_relationship(state,frame(k,duplicate=duplicate))
    return state


def project(cam,x):return 50*np.asarray(x[:2])


def test_proximity_not_ownership_and_ambiguity_not_forced():
    s=update_relationship(None,frame(0))
    assert s['owner'] is None and not s['camera_local_candidates']
    assert not relation(duplicate=True)['camera_local_candidates']


def test_motion_preserves_unobserved_depth_and_does_not_use_current_ball():
    s=relation();x=np.array([3.,5.,1.,0.,0.,7.])
    a=motion_proposal(s,frame(12),x,project,.04)
    b=motion_proposal(s,frame(12,shot=True),x,project,.04)
    assert a==b and a['depth_observed'] is False
    assert np.allclose(a['velocity_mps'],[1,0,7])
    assert abs(a['velocity_covariance'][2][2])<1e-9
    assert np.allclose(a['velocity_projection'],np.diag([0,0,1]))


def test_occlusion_not_fixed_timeout_and_shot_releases():
    s=relation()
    for k in range(12,26):s=update_relationship(s,frame(k,ball=False))
    assert s['candidates'] and s['candidates']['a|p']['uncertainty_px']>20
    assert not update_relationship(s,frame(26,shot=True))['candidates']


def test_branch_state_is_not_mutated_or_contaminated_by_excluded_measurements():
    s=relation();before=repr(s)
    selected=frame(12,shot=True);selected['observations']=[]
    q=update_relationship(s,selected)
    assert q['candidates'] and repr(s)==before
    assert not update_relationship(s,frame(12,shot=True))['candidates']


def test_player_model_is_available_with_camera_local_box_history():
    frames=[frame(k) for k in range(18)]
    engine=OfflineBallIMM(project,OfflineConfig(player_relationship=True,guard_player_candidates=False,beam_width=6,pixel_sigma=2))
    result=engine.run(frames,[3,5,0,1,0,0],np.eye(6)*.01)
    assert any(n['mode']==2 for n in result['hypothesis_nodes'])
    assert all(row.get('player_relationship',{}).get('owner') is None for row in result['frames'])


def test_standard_imm_mixing_includes_between_model_covariance():
    engine=OfflineBallIMM(project,OfflineConfig())
    states=[dict(x=[i*2.,0,0,0,0,0],P=(np.eye(6)*.01).tolist()) for i in range(3)]
    bank=dict(probabilities=[.5,.5,0],states=states)
    out=engine.imm_step(bank,dict(timestamp_s=.04,observations=[]),.04)
    assert out['valid'] and not out['reused_as_beam_likelihood']
    assert out['states'][0]['P'][0][0]>.02
    assert abs(sum(out['probabilities'])-1)<1e-10
    assert bank['states'][0]['x'][0]==0


def test_association_banks_present_without_mixing_camera_histories():
    from soccer_analyzer.tracking.ball_measurement_selection import observation_id
    rows=[frame(k) for k in range(4)]
    for f in rows:
        for o in f['observations']:
            o['image_size']=[1000,1000];o['observation_id']=observation_id(f,o)
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,association_imm=True,beam_width=8))
    r=e.run(rows,[3,5,0,1,0,0],np.eye(6)*.01)
    assert all(q['association_imm']['valid'] for q in r['frames'])
    assert all('association_imm' in q for q in r['hypothesis_nodes'])


def test_player_prediction_keeps_prior_ray_uncertainty_without_resetting_it():
    e=OfflineBallIMM(project)
    s=relation();x=np.array([3.,5.,1.,0.,0.,7.]);P=np.eye(6)*.01;P[5,5]=4.
    pm=motion_proposal(s,frame(12),x,project,.04)
    xp,Pp,C=e.predict(x,P,.04,2,False,pm)
    assert np.isclose(xp[5],7)
    assert 4<=Pp[5,5]<4.1
    assert np.isclose(C[5,5],4.)
    for _ in range(25):xp,Pp,_=e.predict(xp,Pp,.04,2,False,pm)
    assert Pp[5,5]<5.0


def test_ball_crossing_player_is_not_stable_possession_evidence():
    state=None
    for k in range(20):
        f=frame(k);f['observations'][0]['pixel_xy'][0]+=k*6
        state=update_relationship(state,f)
        assert not state['camera_local_candidates']


def test_motion_proposal_timing_does_not_scale_noise_by_current_frame_dt():
    state=relation();x=np.array([3.,5.,1.,0.,0.,7.])
    a=motion_proposal(state,frame(12),x,project,.04)
    b=motion_proposal(state,frame(12),x,project,.02)
    assert np.allclose(a['velocity_covariance'],b['velocity_covariance'])


def test_active_player_identity_is_not_silently_swapped():
    s=relation();x=np.array([3.,5.,1.,0.,0.,7.])
    assert motion_proposal(s,frame(12),x,project,.04,preferred={'camera_id':'a','track_id':'p'})
    assert motion_proposal(s,frame(12),x,project,.04,preferred={'camera_id':'a','track_id':'other'}) is None
    assert motion_proposal(s,frame(12),x,project,.04,preferred={'camera_id':'b','track_id':'p'}) is None


def test_ground_player_branch_does_not_keep_arbitrary_ray_velocity():
    # Perspective camera: z/height and depth cannot be recovered without a
    # support assumption. Ground is a hypothesis, never a new 3D observation.
    def perspective(cam,x):return np.array([100*x[0]/x[1],100*(3-x[2])/x[1]])
    s=relation();x=np.array([3.,5.,0.,8.,6.,0.])
    pm=motion_proposal(s,frame(12),x,perspective,.04,support_plane='ground')
    J=np.column_stack([(perspective('a',x[:3]+np.eye(3)[k]*.001)-perspective('a',x[:3]-np.eye(3)[k]*.001))/.002 for k in range(3)])
    assert np.allclose(J@pm['velocity_mps'],[50,0],atol=.01)
    assert pm['velocity_mps'][2]==0
    engine=OfflineBallIMM(perspective)
    xp,Pp,_=engine.predict(x,np.eye(6)*.1,.04,2,False,pm)
    assert abs(xp[2])<1e-10 and abs(xp[5])<1e-10
    assert pm['depth_observed'] is False


def test_player_guard_rejects_better_pixel_fit_with_large_state_jump():
    from soccer_analyzer.tracking.ball_measurement_selection import observation_id
    rows=[frame(k) for k in range(4)]
    for f in rows:
        for o in f['observations']:o['observation_id']=observation_id(f,o)
    base=[dict(mode='ground',smoothed_x=[3+k*.04,5,0,1,0,0],smoothed_P=np.eye(6).tolist(),
        used_observation_ids=[observation_id(f,f['observations'][0])],excluded_observation_ids=[]) for k,f in enumerate(rows)]
    changed=[dict(r,mode='player') for r in base];changed[2]=dict(changed[2],smoothed_x=[30,5,0,1,0,0])
    audit=OfflineBallIMM(project).player_candidate_audit(rows,base,changed)
    assert not audit['accepted'] and 'larger_unexplained_position_jump' in audit['reasons']


def test_player_guard_keeps_reference_and_reports_rejected_proposal():
    e=OfflineBallIMM(project,OfflineConfig(player_relationship=True,beam_width=6,pixel_sigma=2))
    result=e.run([frame(k) for k in range(18)],[3,5,0,1,0,0],np.eye(6)*.01)
    assert 'player_candidate_audit' in result
    audit=result['player_candidate_audit']
    if not audit['accepted']:
        assert all(r['mode']!='player' for r in result['frames'])


def test_local_refit_never_substitutes_constant_velocity_for_missing_player_model():
    from soccer_analyzer.tracking.ball_segment_recovery import refit_segment
    frames=[frame(k) for k in range(6)]
    rows=[dict(mode='player',smoothed_x=[3+k*.04,5,0,1,0,0],smoothed_P=np.eye(6).tolist()) for k in range(6)]
    repaired,audit=refit_segment(OfflineBallIMM(project),frames,np.array([3,5,0,1,0,0]),np.eye(6),rows)
    assert repaired is None and audit['reason']=='missing_player_process_model'


def test_guarded_player_motion_tracks_accelerating_owner_during_ball_occlusion():
    from soccer_analyzer.tracking.ball_measurement_selection import observation_id
    def camera(cam,x):return 50*np.array([x[0],x[1] if cam=='a' else x[2]])
    frames=[];truth=[]
    for k in range(46):
        t=k*.04;x=3+min(t,.5)+4*max(0,t-.5);truth.append(x)
        f=dict(timestamp_s=t,players=[dict(camera_id='a',track_id='p',bbox=[50*x-20,0,50*x+20,120],observed=True)],observations=[])
        if t<=.4 or t>=1.4:
            for cam in ['a','b']:
                o=dict(camera_id=cam,pixel_xy=camera(cam,[x,2,0]).tolist(),image_size=[1000,1000],confidence=.9)
                o['observation_id']=observation_id(f,o);f['observations'].append(o)
        frames.append(f)
    engine=OfflineBallIMM(camera,OfflineConfig(player_relationship=True,measurement_selection=True,pixel_sigma=2,beam_width=12))
    result=engine.run(frames,[3,2,0,1,0,0],np.eye(6)*.01)
    error=[abs(r['smoothed_x'][0]-x) for r,x in zip(result['frames'],truth)]
    assert result['player_candidate_audit']['accepted']
    assert np.mean(error[11:35])<.25
    assert sum(r['mode']=='player' for r in result['frames'])>10
