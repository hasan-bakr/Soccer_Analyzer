"""Branch-local player relationship; image motion is not a 3-D observation.

Only observations selected by this branch update its relationship. Player motion
is a conditional process proposal, never an additional ball likelihood.
"""
from copy import deepcopy
import numpy as np


def update_relationship(previous, frame):
    state=deepcopy(previous or {})
    t=float(frame['timestamp_s'])
    players={(p['camera_id'],str(p['track_id'])):p for p in frame.get('players',[]) if p.get('observed',True)}
    observations={o['camera_id']:o for o in frame['observations']}
    candidates={}
    for (cam,track),p in players.items():
        key=cam+'|'+track
        b=np.asarray(p['bbox'],float);size=b[2:]-b[:2]
        if np.any(size<=0) or not np.isfinite(b).all():continue
        old=state.get('candidates',{}).get(key)
        history=[] if old is None else [h for h in old.get('bbox_history',[]) if t-h['time']<=.28]
        history.append(dict(time=t,bbox=b.tolist()))
        if cam in observations:
            uv=np.asarray(observations[cam]['pixel_xy'],float)
            rel=(uv-b[:2])/size
            # Broad proximity permits held balls; it never establishes control.
            if np.any(rel < -.15) or np.any(rel > 1.15):continue
            consistent=old is not None and t-old['observed_s']<=.20 and np.linalg.norm(rel-old['relative_xy'])<=.15
            relative_history=([h for h in old.get('relative_history',[]) if t-h['time']<=.4] if consistent else [])
            relative_history.append(dict(time=t,xy=rel.tolist()))
            # Small per-frame changes can still be a ball crossing the bbox.
            # Require stable relative position over the evidence window.
            spread=float(np.max(np.linalg.norm(np.array([h['xy'] for h in relative_history])-rel,axis=1)))
            if spread>.20:
                relative_history=[dict(time=t,xy=rel.tolist())];consistent=False
            count=len(relative_history)
            first=relative_history[0]['time']
            candidates[key]=dict(camera_id=cam,track_id=track,relative_xy=rel.tolist(),
                samples=count,first_s=first,observed_s=t,bbox=b.tolist(),bbox_s=t,
                confidence=min(1.,(t-first)/.4)*min(1.,count/5),uncertainty_px=4.,
                bbox_history=history,relative_history=relative_history)
        elif old is not None:
            gap=t-old['observed_s']
            q=dict(old,bbox=b.tolist(),bbox_s=t,bbox_history=history)
            # No fixed possession timeout: uncertainty, not a 0.4s timer, grows.
            q['uncertainty_px']=4.+40.*gap
            q['confidence']=old['confidence']*np.exp(-(t-old['bbox_s'])/1.5)
            candidates[key]=q
    # Ambiguity remains explicit. Camera-local IDs are never declared global.
    qualified=[q for q in candidates.values() if q['samples']>=4 and t-q['first_s']>=.12 and q['confidence']>=.35]
    bycam={}
    for q in qualified:bycam.setdefault(q['camera_id'],[]).append(q)
    unique=[v[0] for v in bycam.values() if len(v)==1]
    state.update(candidates=candidates,owner=None,owner_status='candidate' if unique else 'ambiguous' if qualified else 'unknown',
        camera_local_candidates=[dict(camera_id=q['camera_id'],track_id=q['track_id'],confidence=q['confidence']) for q in unique])
    return state


def motion_proposal(previous, frame, x, project, dt, preferred=None, support_plane=None):
    """Lift bbox-induced image velocity, retaining ray-direction uncertainty.

    Uses the previous selected ball-relative location and current player bbox.
    Does not read the current ball observation and cannot teleport position.
    Different cameras are not fused without verified person correspondence.
    """
    if not previous or dt<=0:return None
    entries=[]
    players={(p['camera_id'],str(p['track_id'])):p for p in frame.get('players',[]) if p.get('observed',True)}
    for identity in previous.get('camera_local_candidates',[]):
        key=identity['camera_id']+'|'+identity['track_id']
        q=previous['candidates'][key];p=players.get((q['camera_id'],q['track_id']))
        if p is None or frame['timestamp_s']-q['bbox_s']>.12:continue
        b=np.asarray(p['bbox'],float);rel=np.asarray(q['relative_xy'])
        if b.shape!=(4,) or not np.isfinite(b).all() or np.any(b[2:]<=b[:2]):continue
        history=[h for h in q.get('bbox_history',[]) if 0<frame['timestamp_s']-h['time']<=.24]
        history.append(dict(time=frame['timestamp_s'],bbox=b.tolist()))
        if len(history)<3:continue
        times=np.array([h['time'] for h in history]);span=times[-1]-times[0]
        if span<.07 or np.any(np.diff(times)<=0):continue
        boxes=np.array([h['bbox'] for h in history])
        points=boxes[:,:2]+rel*(boxes[:,2:]-boxes[:,:2])
        centered=times-times.mean();denominator=float(centered@centered)
        velocity_px_s=centered@(points-points.mean(0))/denominator
        fit=points.mean(0)+centered[:,None]*velocity_px_s
        residual=np.sqrt(np.mean(np.sum((points-fit)**2,axis=1)))
        # A noisy/changed box identity is not dependable motion evidence.
        if residual>max(4.,.05*(b[3]-b[1])):continue
        cam=q['camera_id'];eps=.001
        J=np.column_stack([(project(cam,x[:3]+np.eye(3)[a]*eps)-project(cam,x[:3]-np.eye(3)[a]*eps))/(2*eps) for a in range(3)])
        if not np.isfinite(J).all() or np.linalg.matrix_rank(J)<2:continue
        if support_plane=='ground':
            # Conditional dribble model: known support plane removes depth
            # ambiguity only for this branch, not for air/carry alternatives.
            if np.linalg.matrix_rank(J[:,:2])<2:continue
            inverse=np.vstack((np.linalg.inv(J[:,:2]),np.zeros((1,2))))
            null=np.zeros((3,3))
        else:
            inverse=np.linalg.pinv(J);null=np.eye(3)-inverse@J
        lifted=inverse@velocity_px_s
        v=lifted+null@x[3:]
        # Bbox jitter and single-view depth ambiguity stay in the covariance.
        # Slope uncertainty depends on the fitted time span, not video dt.
        # Ray uncertainty already lives in the incoming UKF; do not reset it
        # to an invented 8m/s variance at every frame.
        sigma_squared=(2.**2+residual**2)/denominator
        V=inverse@inverse.T*sigma_squared
        entries.append(dict(velocity_mps=v.tolist(),velocity_covariance=V.tolist(),
            camera_id=cam,track_id=q['track_id'],relationship_confidence=q['confidence'],
            source='bbox_relative_motion_proposal',depth_observed=False,
            velocity_projection=null.tolist(),velocity_offset_mps=lifted.tolist(),
            fit_span_s=float(span),fit_error_px=float(residual),
            relationship_uncertainty_px=q['uncertainty_px'],support_plane=support_plane))
    if preferred is not None:
        # Camera-local identities cannot silently become another player or
        # another camera's ID while carrying the same motion hypothesis.
        entries=[q for q in entries if (q['camera_id'],q['track_id'])==(preferred['camera_id'],preferred['track_id'])]
    if not entries:return None
    return max(entries,key=lambda q:q['relationship_confidence'])
