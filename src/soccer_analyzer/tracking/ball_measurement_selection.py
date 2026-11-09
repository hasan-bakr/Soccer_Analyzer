"""Measurement-origin alternatives. No confidence-as-probability assumption."""
from itertools import combinations
import numpy as np


def observation_id(frame, obs):
    return obs.get('observation_id', f"{frame['timestamp_s']:.9f}:{obs['camera_id']}")


def subsets(frame, enabled=True, target_prior=.95):
    observations=frame['observations'];n=len(observations)
    if not enabled:
        yield dict(frame),dict(association_family='ALL',used_observation_ids=[observation_id(frame,o) for o in observations],excluded_observation_ids=[],association_logprior=0.,clutter_loglik=0.)
        return
    for count in range(n,-1,-1):
        for chosen in combinations(range(n),count):
            selected=set(chosen);used=[o for i,o in enumerate(observations) if i in selected]
            excluded=[o for i,o in enumerate(observations) if i not in selected]
            clutter=0.
            for o in excluded:
                width,height=o['image_size']
                if width<=0 or height<=0:raise ValueError('Positive source image size required')
                clutter-=np.log(width*height)
            cams=sorted(o['camera_id'] for o in used)
            family='BOTH' if n==2 and count==2 else '+'.join(cams).upper() if cams else 'NONE'
            metadata=dict(association_family=family,used_observation_ids=[observation_id(frame,o) for o in used],
                          excluded_observation_ids=[observation_id(frame,o) for o in excluded],
                          association_logprior=float(count*np.log(target_prior)+(n-count)*np.log1p(-target_prior)),clutter_loglik=float(clutter))
            yield dict(frame,observations=used),metadata


def selected_frames(frames, rows):
    """Refit cannot reintroduce excluded detector observations."""
    result=[]
    for frame,row in zip(frames,rows):
        ids=row.get('used_observation_ids')
        result.append(dict(frame,observations=frame['observations'] if ids is None else [o for o in frame['observations'] if observation_id(frame,o) in ids]))
    return result


def update_conflict_evidence(old, frame, badness, threshold, dt, tau):
    """Count DISTINCT incompatible observations since incompatibility began."""
    if not frame['observations']:
        return {k:old.get(k,v) for k,v in dict(bad_since=None,bad_count=0,last_bad_observation=None,badness=0.).items()}
    signature=tuple(sorted(observation_id(frame,o) for o in frame['observations']))
    if signature==tuple(old.get('last_bad_observation') or ()):
        return {k:old.get(k,v) for k,v in dict(bad_since=None,bad_count=0,last_bad_observation=None,badness=0.).items()}
    decay=np.exp(-dt/tau)
    average=decay*old.get('badness',0.)+(1-decay)*min(badness,4*threshold)
    if badness<=threshold:
        return dict(bad_since=None,bad_count=0,last_bad_observation=signature,badness=float(average))
    return dict(bad_since=old.get('bad_since') if old.get('bad_since') is not None else frame['timestamp_s'],
                bad_count=old.get('bad_count',0)+1,last_bad_observation=signature,badness=float(average))


def epipolar_diagnostics(models, observations, pixel_sigma=12.):
    """Sampson distance in UNDISTORTED PIXELS. Diagnostics, not another factor."""
    if len(observations)!=2:return None
    import cv2
    a,b=observations;m1=models[a['camera_id']];m2=models[b['camera_id']]
    R1=m1.world_to_cam[:3,:3];t1=m1.world_to_cam[:3,3]
    R2=m2.world_to_cam[:3,:3];t2=m2.world_to_cam[:3,3]
    R=R2@R1.T;t=t2-R@t1
    skew=np.array([[0.,-t[2],t[1]],[t[2],0.,-t[0]],[-t[1],t[0],0.]])
    F=np.linalg.inv(m2.K).T@skew@R@np.linalg.inv(m1.K)
    pts=[]
    for obs,m in ((a,m1),(b,m2)):
        q=cv2.undistortPointsIter(np.array(obs['pixel_xy'],float).reshape(1,1,2),m.K,m.dist,None,m.K,
                                 (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,1e-9)).reshape(2)
        pts.append(np.r_[q,1.])
    u,v=pts;line2=F@u;line1=F.T@v;den=float(np.sum(line2[:2]**2)+np.sum(line1[:2]**2))
    if den<1e-20:return dict(valid=False,reason='degenerate_epipolar_geometry')
    distance=abs(float(v@F@u))/np.sqrt(den)
    return dict(valid=True,sampson_px=float(distance),normalized=float(distance/np.sqrt(pixel_sigma**2+pixel_sigma**2)),
                coordinate_space='undistorted_pixels',used_in_score=False,calibration_verified=False)


def annotate_measurements(frames, models, image_sizes):
    """Immutable observation decoration; geometry only triggers alternatives."""
    result=[];last_seen={};conflict_start=None;last_trigger=None
    for k,frame in enumerate(frames):
        t=frame['timestamp_s'];observations=[];returned=[]
        for obs in frame['observations']:
            cam=obs['camera_id']
            if cam in last_seen and t-last_seen[cam]>.08:returned.append(cam)
            last_seen[cam]=t
            observations.append(dict(obs,observation_id=observation_id(frame,obs),candidate_id=obs.get('candidate_id',0),
                                     source_frame_id=k,capture_timestamp_s=t,image_size=list(image_sizes[cam]),coordinate_space='source_distorted_pixels'))
        geometry=epipolar_diagnostics(models,observations)
        trigger=bool(returned) or bool(geometry and geometry.get('valid') and geometry['normalized']>3.)
        if trigger:
            if last_trigger is None or t-last_trigger>.28:conflict_start=t
            last_trigger=t
        active=last_trigger is not None and t-last_trigger<=.28
        result.append(dict(frame,observations=observations,epipolar=geometry,returned_cameras=returned,
                           conflict_id=f'conflict:{conflict_start:.9f}' if active else None,
                           conflict_start_s=conflict_start if active else None))
    # Future evidence only authorizes a recovery proposal; it is not another
    # measurement likelihood and does not assert a 3D velocity.
    for k,frame in enumerate(result):
        coherent=[]
        for cam in {o['camera_id'] for o in frame['observations']}:
            samples=[]
            for later in result[k:]:
                tau=later['timestamp_s']-frame['timestamp_s']
                if tau>.16:break
                obs=next((o for o in later['observations'] if o['camera_id']==cam),None)
                if obs is not None:samples.append((tau,obs['pixel_xy']))
            if len(samples)<3:continue
            t=np.array([q[0] for q in samples]);y=np.array([q[1] for q in samples])
            if np.max(np.diff(t))>.081:continue
            A=np.column_stack([np.ones(len(t)),t]);fit=A@np.linalg.lstsq(A,y,rcond=None)[0]
            if np.sqrt(np.mean((fit-y)**2))<=24.:coherent.append(cam)
        frame['reacquisition_cameras']=coherent
    return result


def trajectory_quality(project, frames, rows, pixel_sigma=12.):
    """Flag poor finals without deleting hypotheses or clipping their physics."""
    chosen=selected_frames(frames,rows);output=[]
    for i,(frame,row) in enumerate(zip(chosen,rows)):
        x=np.asarray(row['smoothed_x']);flags=[];errors=[]
        for obs in frame['observations']:
            uv=project(obs['camera_id'],x[:3])
            errors.append(float(np.linalg.norm(uv-obs['pixel_xy'])) if np.isfinite(uv).all() else 1e6)
        if errors and max(errors)>4*pixel_sigma:flags.append('selected_measurement_mismatch')
        if frames[i]['observations'] and not frame['observations']:flags.append('no_target_measurement')
        if x[2]<-.2 or x[2]>7.5:flags.append('height_prior_conflict')
        if not (-.3<=x[0]<=42.3 and -.3<=x[1]<=23.6):flags.append('field_prior_conflict')
        residual=None
        if i:
            prev=np.asarray(rows[i-1]['smoothed_x']);dt=frame['timestamp_s']-frames[i-1]['timestamp_s']
            expected=prev[:3]+.5*(prev[3:]+x[3:])*dt
            residual=float(np.linalg.norm(x[:3]-expected)/(.08*np.sqrt(dt/.04)))
            if row.get('contact') or row.get('event_boundary'):
                # Contact can lie at either edge of a sample interval.
                residual=min(residual,float(np.linalg.norm(x[:3]-prev[:3]-prev[3:]*dt)/(.08*np.sqrt(dt/.04))),
                             float(np.linalg.norm(x[:3]-prev[:3]-x[3:]*dt)/(.08*np.sqrt(dt/.04))))
            if residual>6:flags.append('local_position_velocity_conflict')
        result=dict(row,acceptance_flags=flags,selected_pixel_errors=errors,local_motion_residual=residual)
        if flags:result['solution_status']='provisional'
        result['selection_status']='uncertain' if 'no_target_measurement' in flags else 'selected'
        output.append(result)
    return output


def correlated_clutter(frame, association, previous_tracks, sigma_px=24., max_gap_s=.16, tracklet_prior=.01):
    """Conditional clutter tracklets: repeated FP pixels are not fresh uniform events.

    Gaussian/uniform mixture retains support for unrelated clutter. Tracks are
    branch-local and consume only previously excluded observations, never future
    pixels or detector confidence. This is a heuristic clutter motion model.
    """
    tracks=dict(previous_tracks); score=0.; details=[]; t=frame['timestamp_s']
    excluded=set(association['excluded_observation_ids'])
    for obs in frame['observations']:
        cam=obs['camera_id']
        if observation_id(frame,obs) not in excluded:
            tracks.pop(cam,None); continue
        xy=np.asarray(obs['pixel_xy'],float);uniform=-np.log(np.prod(obs['image_size']))
        old=tracks.get(cam);logp=uniform;velocity=np.zeros(2)
        if old is not None and 0<t-old['time']<=max_gap_s:
            dt=t-old['time'];previous=np.asarray(old['xy'])
            predicted=previous+np.asarray(old['velocity'])*dt
            sigma=sigma_px+120.*dt
            gaussian=-np.log(2*np.pi*sigma*sigma)-.5*float(np.sum((xy-predicted)**2))/(sigma*sigma)
            logp=float(np.logaddexp(np.log1p(-tracklet_prior)+uniform,np.log(tracklet_prior)+gaussian))
            velocity=(xy-previous)/dt
        tracks[cam]=dict(time=float(t),xy=xy.tolist(),velocity=velocity.tolist())
        score+=logp;details.append(dict(camera_id=cam,log_likelihood=float(logp),uniform_log_likelihood=float(uniform)))
    return dict(association,clutter_loglik=float(score),clutter_diagnostics=details),tracks
