import numpy as np
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.ball_segment_recovery import refit_segment,pixel_errors


def project(cam,x):
    return 50*np.array([x[0],x[2]]) if cam=='a' else 50*np.array([x[1],x[2]])


def test_single_physical_limit_is_diagnostic_not_death():
    x=np.array([10.,10.,0.,40.,0.,0.]);P=np.eye(6)*.001
    f=dict(timestamp_s=.04,observations=[])
    soft=OfflineBallIMM(project).advance(x,P,.04,0,False,f)
    hard=OfflineBallIMM(project,OfflineConfig(soft_physics=False)).advance(x,P,.04,0,False,f)
    assert np.isfinite(soft['ll']) and not np.isfinite(hard['ll'])
    assert 'mode_speed_limit' in soft['rejection_reasons']


def test_uncertain_geometry_and_no_teleportation():
    e=OfflineBallIMM(project);x=np.array([43.,10.,1.,0.,0.,0.])
    assert e.geometry_cost(x,np.eye(6)*.01,1)>e.geometry_cost(x,np.eye(6)*4,1)
    n=e.advance(x,np.eye(6)*.01,.04,0,True,dict(timestamp_s=.04,observations=[]))
    assert not np.isfinite(n['ll'])


def test_posterior_velocity_revision_not_a_hard_acceleration_gate():
    e=OfflineBallIMM(project,OfflineConfig(max_acceleration_mps2=.0001))
    f=dict(timestamp_s=.04,observations=[dict(camera_id='a',pixel_xy=[510.,5.])])
    n=e.advance(np.array([10.,10.,1.,0.,0.,0.]),np.eye(6),.04,1,False,f)
    assert 'acceleration_without_supported_event' in n['rejection_reasons']
    assert np.isfinite(n['ll'])
    assert np.isclose(n['ll'],n['diagnostics']['camera_log_likelihood']-n['diagnostics']['geometry_penalty'])


def make_shot():
    rows=[];initial=[]
    for k in range(16):
        t=k*.04;xyz=np.array([10+2*min(t,.2),5+7*max(0,t-.2),0.])
        obs=[] if k==6 else [dict(camera_id=cam,pixel_xy=project(cam,xyz).tolist()) for cam in ('a','b')]
        rows.append(dict(timestamp_s=t,observations=obs))
        initial.append(dict(smoothed_x=[10+2*t,5,0,2,0,0],smoothed_P=(np.eye(6)*.1).tolist(),filtered_x=[10+2*t,5,0,2,0,0],mode='ground'))
    rows[6]['contact_event']=dict(event_id='shot',timestamp_s=.2,evidence=[])
    return rows,initial


def test_future_refit_returns_to_shot_and_counts_measurements_once():
    e=OfflineBallIMM(project,OfflineConfig(pixel_sigma=2));frames,initial=make_shot()
    result,audit=refit_segment(e,frames,np.array(initial[0]['smoothed_x']),np.eye(6)*.01,initial)
    assert audit['accepted'] and result is not None
    import json
    json.dumps(result,allow_nan=False)
    assert audit['observation_factor_count']==sum(len(f['observations']) for f in frames[1:])
    assert not audit['anchor_pixels_reused'] and audit['stereo_xyz_factor_count']==0
    assert result[6]['smoothed_x'][4]>4
    assert np.linalg.norm(np.array(result[7]['smoothed_x'])[:3]-[10.4,5.56,0])<.2
    assert result[6]['evidence_until_s']==frames[-1]['timestamp_s']
    assert initial[6]['smoothed_x'][4]==0 # input immutable
    assert all(np.linalg.eigvalsh(r['smoothed_P']).min()>0 for r in result)


def test_monocular_depth_not_claimed_exact():
    e=OfflineBallIMM(project,OfflineConfig(pixel_sigma=2));frames,initial=make_shot()
    for f in frames:f['observations']=[o for o in f['observations'] if o['camera_id']=='b']
    P=np.eye(6);P[0,0]=9
    result,audit=refit_segment(e,frames,np.array(initial[0]['smoothed_x']),P,initial)
    assert audit['accepted']
    assert result[-1]['smoothed_P'][0][0]>1


def test_pruning_waits_for_evidence_and_records_capacity_separately():
    e=OfflineBallIMM(project,OfflineConfig(pixel_sigma=1,beam_width=6,persistent_badness=.01,prune_score_gap=.1))
    frames=[dict(timestamp_s=k*.04,observations=[dict(camera_id=c,pixel_xy=project(c,[10+k*.02,5,0])) for c in ('a','b')]) for k in range(35)]
    r=e.run(frames,[10,5,0,.5,0,0],np.eye(6)*.01)
    rejected=[p for p in r['pruning'] if p['reason']=='persistent_inconsistency']
    assert rejected and all(p['timestamp_s']>e.config.family_protection_s for p in rejected)
    assert any(p['reason']=='capacity_prune' for p in r['pruning'])


def test_failed_prefix_remains_a_proposal_until_refit():
    from soccer_analyzer.tracking.ball_segment_recovery import seed_from_failed_trace
    e=OfflineBallIMM(project,OfflineConfig(soft_physics=False,max_acceleration_mps2=.000001))
    frames,initial=make_shot();x=np.array(initial[0]['smoothed_x']);P=np.eye(6)*.01
    import pytest
    with pytest.raises(ValueError):e.run(frames,x,P)
    seed=seed_from_failed_trace(e,frames)
    assert seed['seed_only'] and len(seed['frames'])==len(frames)
    assert seed['frames'][-1]['solution_status']=='unresolved'
    assert np.allclose(seed['frames'][0]['smoothed_x'],x)


def test_local_splice_refit_preserves_shared_positions_and_reports_conditional_covariance():
    from soccer_analyzer.tracking.ball_segment_recovery import refit_segment,RecoveryConfig
    def camera(cam,x):return 50*np.asarray(x[:2])
    engine=OfflineBallIMM(camera)
    frames=[];initial=[]
    for k in range(12):
        t=k*.04;true=np.array([10+t,5,0,1,0,0.])
        frames.append(dict(timestamp_s=t,observations=[dict(camera_id='a',pixel_xy=camera('a',true[:3]).tolist())]))
        biased=true.copy();biased[0]+=.2
        initial.append(dict(mode='ground',smoothed_x=biased.tolist(),smoothed_P=(np.eye(6)*.1).tolist()))
    fixed={0:[10,5,0],11:[10.44,5,0]}
    repaired,audit=refit_segment(engine,frames,np.array(initial[0]['smoothed_x']),np.eye(6)*4,initial,
        config=RecoveryConfig(max_attempts=1,max_nfev=40),fixed_positions=fixed)
    assert repaired is not None and audit['accepted']
    for i,target in fixed.items():assert np.linalg.norm(np.array(repaired[i]['smoothed_x'])[:3]-target)<1e-3
    assert audit['fixed_position_indices']==[0,11]
    assert repaired[0]['covariance_kind']=='conditional_local_laplace_with_incoming_uncertainty'
    assert np.linalg.eigvalsh(np.array(repaired[0]['smoothed_P'])-np.array(initial[0]['smoothed_P'])).min()>-1e-7


def test_window_refit_redistributes_teleport_seed_into_continuous_motion():
    from soccer_analyzer.tracking.ball_segment_recovery import refit_segment,RecoveryConfig
    def camera(cam,x):return 50*np.asarray(x[:2])
    engine=OfflineBallIMM(camera)
    frames=[];seed=[]
    for k in range(20):
        t=k*.04;point=[10+6*t,5,0]
        observations=[] if 0<k<10 else [dict(camera_id='a',pixel_xy=camera('a',point).tolist())]
        frames.append(dict(timestamp_s=t,observations=observations))
        seed.append(dict(mode='ground',smoothed_x=[10 if k<10 else 14.56,5,0,0,0,0],smoothed_P=(np.eye(6)*4).tolist()))
    repaired,audit=refit_segment(engine,frames,np.array(seed[0]['smoothed_x'],float),np.eye(6)*4,seed,
        config=RecoveryConfig(max_attempts=1,max_nfev=5,continuation_nfev=80),fixed_positions={0:[10,5,0],19:[14.56,5,0]})
    assert repaired is not None and audit['position_process_loss']=='quadratic'
    assert audit['selected']['optimizer_passes']==2
    positions=np.array([r['smoothed_x'][:3] for r in repaired])
    assert np.linalg.norm(np.diff(positions,axis=0),axis=1).max()<.5
    assert audit['selected']['absolute_quality']['position_residual_max']<6
