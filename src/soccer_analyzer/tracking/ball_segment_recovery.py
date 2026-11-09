"""Bounded offline local refit. Pixels/process factors each enter once.

Not a calibrated posterior or independent 3D truth. The anchor predates all
measurement factors. Stereo is used through pixels, never an extra XYZ factor.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from .ball_measurement_selection import selected_frames


@dataclass(frozen=True)
class RecoveryConfig:
    max_window_s: float = 2.
    max_attempts: int = 3
    max_nfev: int = 80
    continuation_nfev: int = 80
    position_process_sigma_m: float = .08
    velocity_process_sigma_mps: float = 1.5
    impulse_sigma_mps: float = 20.
    geometry_sigma_m: float = .3


def pixel_errors(project, frames, states):
    errors=[]
    for frame,state in zip(frames,states):
        for obs in frame['observations']:
            uv=project(obs['camera_id'],np.asarray(state)[:3])
            errors.append(float(np.linalg.norm(uv-obs['pixel_xy'])) if np.isfinite(uv).all() else 1e6)
    return errors


def refit_segment(engine, frames, x0, P0, initial, config=None, fixed_positions=None):
    """Return best local proposal and full audit; no mutation of input history.

    A joint state sequence makes position continuous across velocity impulses.
    Three event offsets are tested; no hard speed/acceleration acceptance gate.
    Local Laplace covariance is approximate and preserves the anchor uncertainty
    in weakly observed directions via the prior, not via a stereo pseudo-factor.
    """
    cfg=config or RecoveryConfig(); c=engine.config; n=len(frames)
    fixed_positions={int(i):np.asarray(x,float) for i,x in (fixed_positions or {}).items()}
    if any(i<0 or i>=n or x.shape!=(3,) or not np.isfinite(x).all() for i,x in fixed_positions.items()):
        raise ValueError('Invalid fixed window positions')
    raw_count=sum(len(f['observations']) for f in frames[1:])
    frames=selected_frames(frames,initial)
    audit=dict(attempts=[],accepted=False,observation_factor_count=sum(len(f['observations']) for f in frames[1:]),
               raw_observation_count=raw_count,excluded_observation_count=raw_count-sum(len(f['observations']) for f in frames[1:]),
               anchor_pixels_reused=False,stereo_xyz_factor_count=0,
               evidence_until_s=frames[-1]['timestamp_s'],fixed_position_indices=sorted(fixed_positions))
    if audit['observation_factor_count']<3:
        audit['reason']='insufficient_selected_measurements';return None,audit
    if n<4 or frames[-1]['timestamp_s']-frames[0]['timestamp_s']>cfg.max_window_s+.001:
        audit['reason']='insufficient_data_or_window_budget';return None,audit
    times=np.array([f['timestamp_s'] for f in frames]);dt=np.diff(times)
    events=[i for i,f in enumerate(frames) if i and f.get('contact_event')]
    if not events:
        events=[i for i,f in enumerate(frames) if i and f.get('motion_event_candidate')][:1]
    seed=np.array([r['smoothed_x'] for r in initial],float)
    modes=np.array([engine.modes.index(r['mode']) for r in initial])
    player_motion=[r.get('player_motion') or f.get('player_motion') for r,f in zip(initial,frames)]
    if any(m==2 and pm is None for m,pm in zip(modes,player_motion)):
        audit['reason']='missing_player_process_model';return None,audit
    def player_step(previous,index,h):
        pm=player_motion[index]
        if 'velocity_projection' in pm:
            velocity=np.asarray(pm['velocity_projection'])@previous[3:]+pm['velocity_offset_mps']
        else:velocity=np.asarray(pm['velocity_mps'],float).copy()
        position=previous[:3]+velocity*h
        if pm.get('support_plane')=='ground':
            position[2]=0.;velocity[2]=0.
        return position,velocity
    L=np.linalg.cholesky(engine.psd(P0));prior_whitener=np.linalg.solve(L,np.eye(6))
    obs=[(i,o) for i,f in enumerate(frames[1:],1) for o in f['observations']]
    # Fixed layout: prior + cameras + transitions + ground constraints + geometry.
    count=6+2*len(obs)+6*(n-1)+2*n+3*n+3*len(fixed_positions)
    sparsity=lil_matrix((count,6*n),dtype=int);row=0
    sparsity[row:row+6,:6]=1;row+=6
    for i,o in obs:sparsity[row:row+2,6*i:6*i+6]=1;row+=2
    for i in range(1,n):sparsity[row:row+6,6*(i-1):6*(i+1)]=1;row+=6
    for size in (2,3):
        for i in range(n):sparsity[row:row+size,6*i:6*i+6]=1;row+=size
    for i in fixed_positions:sparsity[row:row+3,6*i:6*i+3]=1;row+=3
    quadratic_rows=np.zeros(count,dtype=bool)
    if fixed_positions:
        quadratic_rows[:6]=True
        for i in range(n-1):
            begin=6+2*len(obs)+6*i;quadratic_rows[begin:begin+3]=True
        quadratic_rows[count-3*len(fixed_positions):]=True
    def mixed_loss(z):
        root=np.sqrt(1+z)
        rho=np.vstack((2*(root-1),1/root,-.5/(root**3)))
        rho[0,quadratic_rows]=z[quadratic_rows];rho[1,quadratic_rows]=1.;rho[2,quadratic_rows]=0.
        return rho
    audit['position_process_loss']='quadratic' if fixed_positions else 'soft_l1'
    best=None
    for attempt,offset in enumerate((0,-1,1)[:cfg.max_attempts]):
        boundaries={min(n-1,max(1,i+offset)) for i in events}
        boundaries.update(i for i in range(1,n) if modes[i]!=modes[i-1] and 2 in (modes[i],modes[i-1]))
        def residual(flat):
            states=flat.reshape(n,6);values=list(prior_whitener@(states[0]-x0))
            for i,o in obs:
                uv=engine.project(o['camera_id'],states[i,:3])
                values.extend((uv-o['pixel_xy'])/c.pixel_sigma if np.isfinite(uv).all() else [1e4,1e4])
            for i in range(1,n):
                h=dt[i-1];a=states[i-1];b=states[i]
                gravity=np.array([0.,0.,-c.gravity]) if modes[i]==1 else np.zeros(3)
                # State at i is after any instantaneous contact at that sample.
                # Position to contact uses pre-contact velocity, never averages
                # pre/post shot velocities across a discontinuity.
                predp=a[:3]+a[3:]*h+.5*gravity*h*h
                predv=a[3:]+gravity*h
                if modes[i]==0:
                    speed=np.linalg.norm(a[3:5]);decel=min(c.ground_deceleration_mps2,speed/max(h,1e-9))
                    dv=-decel*a[3:5]/max(speed,1e-9)
                    predp[:2]+=.5*dv*h*h;predv[:2]+=dv*h
                if modes[i]==2:predp,predv=player_step(a,i,h)
                scale=np.sqrt(h/.04)
                values.extend((b[:3]-predp)/(cfg.position_process_sigma_m*scale))
                velocity_sigma=cfg.impulse_sigma_mps if i in boundaries else cfg.velocity_process_sigma_mps*scale
                values.extend((b[3:]-predv)/velocity_sigma)
            for i,state in enumerate(states):
                values.extend([state[2]/.12,state[5]/.5] if modes[i]==0 or (modes[i]==2 and player_motion[i].get('support_plane')=='ground') else [0.,0.])
            for state in states:
                for axis,(lo,hi) in enumerate(((-c.field_margin_m,c.field_length_m+c.field_margin_m),(-c.field_margin_m,c.field_width_m+c.field_margin_m),(-.2,c.max_height_m))):
                    values.append(max(0.,lo-state[axis],state[axis]-hi)/cfg.geometry_sigma_m)
            for index,position in fixed_positions.items():
                # Conditional splice constraint, not an extra detector datum.
                # The adjacent path is held fixed in this bounded repair.
                values.extend((states[index,:3]-position)/1e-4)
            return np.asarray(values)
        def robust_cost(r):return float(np.sum(mixed_loss(r*r)[0]))
        before=robust_cost(residual(seed.ravel()))
        fit=least_squares(residual,seed.ravel(),jac_sparsity=sparsity.tocsr(),loss=mixed_loss,max_nfev=cfg.max_nfev,ftol=1e-4,xtol=1e-4,gtol=1e-4)
        total_nfev=fit.nfev;optimizer_passes=1
        if fixed_positions and fit.status==0 and cfg.continuation_nfev>0 and robust_cost(residual(fit.x))<before:
            # A bounded continuation from the improving iterate, never approval
            # merely because a budget expired. Success/absolute checks remain.
            fit=least_squares(residual,fit.x,jac_sparsity=sparsity.tocsr(),loss=mixed_loss,
                              max_nfev=cfg.continuation_nfev,ftol=1e-4,xtol=1e-4,gtol=1e-4)
            total_nfev+=fit.nfev;optimizer_passes+=1
        states=fit.x.reshape(n,6);after=robust_cost(residual(fit.x))
        old_error=pixel_errors(engine.project,frames[1:],seed[1:]);new_error=pixel_errors(engine.project,frames[1:],states[1:])
        # Relative improvement alone cannot approve a grossly inconsistent fit.
        position_errors=[];velocity_errors=[]
        for j in range(1,n):
            h=dt[j-1];g=np.array([0.,0.,-c.gravity]) if modes[j]==1 else np.zeros(3)
            expected=states[j-1,:3]+states[j-1,3:]*h+.5*g*h*h
            expected_velocity=states[j-1,3:]+g*h
            if modes[j]==2:expected,expected_velocity=player_step(states[j-1],j,h)
            position_errors.append(float(np.linalg.norm(states[j,:3]-expected)/(cfg.position_process_sigma_m*np.sqrt(h/.04))))
            if j not in boundaries:
                velocity_errors.append(float(np.linalg.norm(states[j,3:]-expected_velocity)/(cfg.velocity_process_sigma_mps*np.sqrt(h/.04))))
        quality=dict(pixel_p95=float(np.percentile(new_error,95)),position_residual_max=max(position_errors,default=0.),velocity_residual_max=max(velocity_errors,default=0.))
        quality_ok=(quality['pixel_p95']<=4*c.pixel_sigma and quality['position_residual_max']<=6 and quality['velocity_residual_max']<=6)
        eligible=(bool(fit.success) and np.isfinite(states).all() and after<before and np.mean(new_error)<=np.mean(old_error)
                  and (quality_ok or not c.measurement_selection))
        record=dict(attempt=attempt,event_offset_frames=offset,event_indices=sorted(boundaries),solver_success=bool(fit.success),nfev=total_nfev,optimizer_passes=optimizer_passes,
                    absolute_quality=quality,absolute_quality_pass=bool(quality_ok),objective_before=before,objective_after=after,pixel_mean_before=float(np.mean(old_error)),pixel_mean_after=float(np.mean(new_error)),eligible=bool(eligible))
        audit['attempts'].append(record)
        if eligible and (best is None or after<best[0]):best=(after,states,fit,boundaries,record)
    if best is None:audit['reason']='no_improving_refit';return None,audit
    _,states,fit,boundaries,record=best
    # Gauss-Newton covariance; weak directions retained by prior/factors.
    jac=fit.jac.toarray() if hasattr(fit.jac,'toarray') else fit.jac
    values,vectors=np.linalg.eigh(jac.T@jac)
    covariance=(vectors*(1/np.maximum(values,1e-8)))@vectors.T
    result=[]
    for i,(old,state) in enumerate(zip(initial,states)):
        row=dict(old);P=engine.psd(covariance[6*i:6*i+6,6*i:6*i+6])
        if fixed_positions:
            # Conditional endpoint constraints must not manufacture absolute
            # certainty; carry incoming uncertainty conservatively. This is
            # not a full global posterior covariance reconstruction.
            P=engine.psd(P+np.asarray(old['smoothed_P']))
        sigma=float(np.sqrt(np.linalg.eigvalsh(P[:3,:3]).max()))
        row.update(smoothed_x=state.tolist(),smoothed_P=P.tolist(),position_sigma_m=sigma,
                   uncertain=sigma>c.max_position_sigma_m,solution_status='provisional' if sigma>c.max_position_sigma_m else 'resolved',
                   source='offline_local_refit',solution_revision=old.get('solution_revision',0)+1,
                   evidence_until_s=times[-1],event_boundary=bool(i==0 or i in boundaries or (i>0 and modes[i]!=modes[i-1])),
                   smoothing_fallback=False,covariance_kind='conditional_local_laplace_with_incoming_uncertainty' if fixed_positions else 'approximate_local_laplace',recovery_attempts=len(audit['attempts']))
        result.append(row)
    audit.update(accepted=True,selected=record,reason='joint_local_refit_improved',covariance_kind='conditional_local_laplace_with_incoming_uncertainty' if fixed_positions else 'approximate_local_laplace')
    return result,audit


def seed_from_failed_trace(engine, frames):
    """Preserve surviving prefix; extrapolated tail is a proposal, never final."""
    trace=engine.trace;failure=trace.get('failure')
    if not failure or not failure.get('previous_beam'):return None
    beam=failure['previous_beam'];nodes=trace['nodes']
    path=max(beam,key=lambda b:b['score']);idx=path['node'];chain=[]
    while idx is not None:
        node=nodes[idx];chain.append(node);idx=node['parent']
    chain.reverse();rows=[]
    for node in chain:
        rows.append(dict(timestamp_s=node['timestamp_s'],mode=engine.modes[node['mode']],
                         filtered_x=node['x'].tolist(),smoothed_x=node['x'].tolist(),smoothed_P=node['P'].tolist(),
                         event_boundary=node['boundary'],source='preserved_prefix',solution_status='provisional'))
    while len(rows)<len(frames):
        i=len(rows);old=rows[-1];mode=engine.modes.index(old['mode'])
        x,P,_=engine.predict(np.array(old['smoothed_x']),np.array(old['smoothed_P']),
                            frames[i]['timestamp_s']-frames[i-1]['timestamp_s'],mode,False,frames[i].get('player_motion'))
        rows.append(dict(timestamp_s=frames[i]['timestamp_s'],mode=old['mode'],filtered_x=x.tolist(),smoothed_x=x.tolist(),
                         smoothed_P=P.tolist(),event_boundary=False,source='recovery_proposal_only',solution_status='unresolved'))
    return dict(frames=rows,hypothesis_nodes=nodes,final_beam=beam,imm_history=trace['history'],seed_only=True)


def reassociate_quality_windows(engine, frames, rows, max_windows=3, robust=False):
    """Bounded raw-measurement reopening inside long episodes.

    A candidate must improve quality without increasing local measurement
    exclusions or creating a new boundary jump. Failed repairs remain marked.
    No detector data or original rows are mutated.
    """
    from .ball_measurement_selection import trajectory_quality
    result=[dict(r) for r in rows];audits=[];covered=-1;solver_attempts=0
    trigger={'local_position_velocity_conflict','selected_measurement_mismatch'}
    def quality(values, raw):
        checked=trajectory_quality(engine.project,raw,values,engine.config.pixel_sigma)
        severe=sum(len(set(q['acceptance_flags']) & trigger) for q in checked)
        missing=sum(len(q.get('excluded_observation_ids',[])) for q in checked)
        return (severe,missing),checked
    _,checked=quality(result,frames)
    for index,row in enumerate(checked):
        if index<=covered or not (set(row['acceptance_flags']) & trigger):continue
        if solver_attempts>=max_windows:break
        initial_start=max(0,index-5);start=initial_start
        if robust:
            def supported(j):
                ids=result[j].get('used_observation_ids')
                return bool(frames[j]['observations']) if ids is None else bool(ids)
            # Rewind across the unsupported gap, retaining the bounded fit.
            while start>0 and (not supported(start) or set(checked[start].get('acceptance_flags',[])) & trigger):
                if frames[index]['timestamp_s']-frames[start-1]['timestamp_s']>2.:break
                start-=1
            if not supported(start) or set(checked[start].get('acceptance_flags',[])) & trigger:
                audits.append(dict(start=start,end=index,accepted=False,reason='no_supported_anchor_within_budget'))
                continue
        else:
            # Preserve the accepted v5 policy unless explicitly opting in.
            while start<index and set(checked[start].get('acceptance_flags',[])) & trigger:start+=1
            if start==index:continue
        end=index
        window_s=2. if robust else 1.6
        while end+1<len(frames) and frames[end+1]['timestamp_s']-frames[start]['timestamp_s']<=window_s:end+=1
        covered=end
        solver_attempts+=1
        raw=frames[start:end+1];old=result[start:end+1]
        audit=dict(start=start,end=end,accepted=False,raw_measurements_reopened=True,robust_policy=robust,
                   solver_attempt=solver_attempts,original_start=initial_start,anchor_backtracked_frames=initial_start-start,
                   anchor_age_at_trigger_s=frames[index]['timestamp_s']-frames[start]['timestamp_s'])
        try:
            proposal=engine.run(raw,np.array(old[0]['smoothed_x']),np.array(old[0]['smoothed_P']),old[0]['mode'])
            candidate=proposal['frames'];audit['player_candidate_audit']=proposal.get('player_candidate_audit')
            fixed={}
            if robust and start>0:fixed[0]=old[0]['smoothed_x'][:3]
            if robust and end+1<len(frames):fixed[len(raw)-1]=old[-1]['smoothed_x'][:3]
            fitted,fit_audit=refit_segment(engine,raw,np.array(old[0]['smoothed_x']),np.array(old[0]['smoothed_P']),candidate,fixed_positions=fixed)
            if fitted is not None:candidate=fitted
            # Include fixed adjacent endpoints when checking the splice.
            lo=max(0,start-1);hi=min(len(frames),end+2)
            before=result[lo:hi]
            after=result[lo:start]+candidate+result[end+1:hi]
            old_q,_=quality(before,frames[lo:hi]);new_q,_=quality(after,frames[lo:hi])
            boundary_checks=[]
            for label,pair in [('left',0 if robust and start>0 else None),('right',len(before)-2 if robust and end+1<len(frames) else None)]:
                if pair is None:continue
                h=frames[lo+pair+1]['timestamp_s']-frames[lo+pair]['timestamp_s']
                def excess(values):
                    a=np.asarray(values[pair]['smoothed_x']);b=np.asarray(values[pair+1]['smoothed_x'])
                    delta=b[:3]-a[:3];segment=(b[3:]-a[3:])*h;v0=a[3:]*h
                    fraction=np.clip((delta-v0)@segment/max(segment@segment,1e-12),0,1)
                    return max(0.,float(np.linalg.norm(delta-v0-fraction*segment))/(engine.config.continuity_sigma_m*np.sqrt(h/.04))-3.)
                old_edge,new_edge=excess(before),excess(after)
                boundary_checks.append(dict(edge=label,before_excess=old_edge,after_excess=new_edge,passed=new_edge<=old_edge+.25))
            accepted=new_q[0]<old_q[0] and new_q[1]<=old_q[1] and all(q['passed'] for q in boundary_checks)
            audit['boundary_continuity']=boundary_checks
            audit.update(before_quality=list(old_q),after_quality=list(new_q),accepted=accepted,refit=fit_audit)
            if accepted:
                for q in candidate:q.update(source='offline_quality_reassociation',solution_revision=q.get('solution_revision',0)+1)
                result[start:end+1]=candidate
        except ValueError as exc:audit['reason']=str(exc)
        audits.append(audit)
    return result,audits
