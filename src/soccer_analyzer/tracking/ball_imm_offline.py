"""Offline IMM diagnostics + conditional beam selection + event-segmented URTS.

Optional measurement-origin branches retain target/clutter alternatives.
Coordinates preserve the legacy UKF z=0 ground convention (not centre height).
Player mode requires an external metric velocity AND covariance; bbox alone is
not a 3D measurement. Aerodynamics remain experimental/unimplemented.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from .player_ball_relationship import update_relationship, motion_proposal
from .ball_measurement_selection import trajectory_quality, subsets, selected_frames, update_conflict_evidence, observation_id, correlated_clutter


@dataclass(frozen=True)
class OfflineConfig:
    serialize_hypotheses: bool = True
    association_imm: bool = False
    guard_player_candidates: bool = True
    player_relationship: bool = False
    measurement_selection: bool = False
    target_measurement_prior: float = .95
    reacquisition_position_sigma_m: float = 2. # proposal only, not continuity prior
    reacquisition_velocity_sigma_mps: float = 8.
    reacquisition_log_penalty: float = 6.
    clutter_tracklet_prior: float = .01
    association_protection_s: float = .8
    continuity_sigma_m: float = .08
    evidence_min_span_s: float = .12
    soft_physics: bool = True
    family_protection_s: float = .28
    evidence_tau_s: float = .16
    persistent_badness: float = 9.
    prune_score_gap: float = 12.
    geometry_weight: float = 2.
    geometry_floor_m: float = .3
    beam_width: int = 12
    pixel_sigma: float = 12.
    acceleration_sigma: float = 2.
    gravity: float = 9.81
    switch_rate: float = .6
    transition_velocity_sigma: float = .5
    event_velocity_sigma: float = 8.
    ground_deceleration_mps2: float = .8
    ground_max_speed_mps: float = 30.
    air_max_speed_mps: float = 50.
    max_acceleration_mps2: float = 80.
    event_max_acceleration_mps2: float = 600.
    max_position_correction_m: float = .75
    max_kinematic_error_m: float = .35
    field_length_m: float = 42.
    field_width_m: float = 23.3
    field_margin_m: float = .3
    max_height_m: float = 7.5
    landing_height_m: float = .35
    contact_fit_window_s: float = .28
    contact_fit_max_error_px: float = 30.
    contact_branch_penalty: float = 3.
    contact_velocity_sigma: float = 3.
    max_position_sigma_m: float = 3.


class OfflineBallIMM:
    modes = ("ground", "air", "player")

    def __init__(self, project, config=None, *, project_many=None):
        self.project_many = project_many
        self.project = project
        self.config = config or OfflineConfig()
        if not 0 < self.config.target_measurement_prior < 1:
            raise ValueError("target prior must be in (0,1)")
        if self.config.measurement_selection and self.config.beam_width < 8:
            raise ValueError("measurement selection needs beam_width >= 8")
        if self.config.beam_width < 3:
            raise ValueError("beam_width must preserve at least one path per mode")
        self.w = np.r_[0., np.full(12, 1/12)]
        self.wc = self.w.copy(); self.wc[0] = 2.
        self._transition_cache = {}
        self._eye3 = np.eye(3)
        self._eye6_eps = np.eye(6) * 1e-6

    @staticmethod
    def psd(P):
        P=(P+P.T)/2
        values,vectors=np.linalg.eigh(P)
        # Relative floor prevents loss of the absolute jitter at large scales.
        floor=max(1e-8,float(np.max(np.abs(values)))*1e-10)
        return (vectors*np.maximum(values,floor))@vectors.T

    def sigma(self, x, P):
        try:
            L = np.linalg.cholesky(6.0 * P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(6.0 * self.psd(P))
        return np.vstack((x, x + L.T, x - L.T))

    def transition(self, dt, player):
        # Continuous-time Markov generator, independent of video FPS.
        key = (round(float(dt), 6), player is None)
        cached = self._transition_cache.get(key)
        if cached is not None:
            return cached
        Q = np.full((3, 3), self.config.switch_rate/2)
        np.fill_diagonal(Q, -self.config.switch_rate)
        T = expm(Q*dt)
        if player is None:
            T[:, 2] = 0
        T = T/T.sum(axis=1, keepdims=True)
        self._transition_cache[key] = T
        return T

    def predict(self, x, P, dt, mode, switched, player):
        P = P.copy()
        if switched:
            P[3:, 3:] += np.eye(3)*self.config.transition_velocity_sigma**2
        sig = self.sigma(x, P); out = sig.copy()
        out[:, :3] += sig[:, 3:]*dt
        if mode == 0:
            speed=np.linalg.norm(sig[:,3:5],axis=1)
            factor=np.maximum(0,1-self.config.ground_deceleration_mps2*dt/np.maximum(speed,1e-9))
            out[:,3:5]=sig[:,3:5]*factor[:,None]
            out[:,:2]=sig[:,:2]+.5*(sig[:,3:5]+out[:,3:5])*dt
            out[:, 2] = 0; out[:, 5] = 0
        elif mode == 1:
            out[:, 2] -= .5*self.config.gravity*dt*dt
            out[:, 5] -= self.config.gravity*dt
        else:
            if 'velocity_projection' in player:
                # A single image constrains only two velocity components.
                # Preserve each sigma point's unobserved ray component and
                # its cross covariance instead of replacing it by one mean.
                projection=np.asarray(player['velocity_projection'],float)
                offset=np.asarray(player['velocity_offset_mps'],float)
                velocities=sig[:,3:]@projection.T+offset
                out[:,:3]=sig[:,:3]+velocities*dt
                out[:,3:]=velocities
                if player.get('support_plane')=='ground':
                    out[:,2]=0.;out[:,5]=0.
            else:
                v = np.asarray(player['velocity_mps'], float)
                out[:, :3] = sig[:, :3]+v*dt
                out[:, 3:] = v
        mean = self.w@out
        dx = sig-x; dy = out-mean
        cross = (dx.T*self.wc)@dy
        G = np.vstack((np.eye(3)*dt*dt/2, np.eye(3)*dt))
        cov = (dy.T*self.wc)@dy + G@G.T*self.config.acceleration_sigma**2 + np.eye(6)*1e-6
        if mode == 2:
            V = self.psd(np.asarray(player['velocity_covariance'], float))
            B = np.vstack((np.eye(3)*dt, np.eye(3)))
            cov += B@V@B.T
        return mean, self.psd(cov), cross

    def update(self, x, P, observations):
        if not observations:
            return x, P, 0.
        sig = self.sigma(x, P)
        if self.project_many is None:
            pixels = np.array([np.concatenate([self.project(o['camera_id'], s[:3]) for o in observations]) for s in sig])
        else:
            pixels = np.concatenate([self.project_many(o['camera_id'], sig[:, :3]) for o in observations], axis=1)
        if not np.isfinite(pixels).all():
            return x, P, -np.inf
        mean = self.w@pixels; dy = pixels-mean; dx = sig-x
        r = np.concatenate([o['pixel_xy'] for o in observations])-mean
        C = (dx.T*self.wc)@dy
        pix_var = self.config.pixel_sigma**2
        if len(observations) == 1:
            S = (dy.T * self.wc) @ dy
            S[0, 0] += pix_var
            S[1, 1] += pix_var
            a00, a01, a10, a11 = S[0, 0], 0.5 * (S[0, 1] + S[1, 0]), 0.5 * (S[0, 1] + S[1, 0]), S[1, 1]
            det = a00 * a11 - a01 * a10
            if det > 1e-12 and a00 > 0 and a11 > 0:
                S[0, 1] = S[1, 0] = a01
                inv_S = np.array([[a11 / det, -a01 / det], [-a10 / det, a00 / det]])
                K = C @ inv_S
                quad = float(r @ (inv_S @ r))
                logL = -0.5 * (quad + np.log(det) + 2.0 * np.log(2.0 * np.pi))
                return x + K @ r, self.psd(P - K @ S @ K.T), float(logL)
        variances = [pix_var] * (2 * len(observations))
        S = self.psd((dy.T*self.wc)@dy+np.diag(variances))
        K = np.linalg.solve(S, C.T).T
        logL = -.5*(r@np.linalg.solve(S, r)+np.linalg.slogdet(S)[1]+len(r)*np.log(2*np.pi))
        return x+K@r, self.psd(P-K@S@K.T), float(logL)

    def geometry_cost(self, x, P, mode):
        """Soft independent geometry prior; camera/process residuals excluded."""
        c = self.config
        bounds = [(-c.field_margin_m, c.field_length_m+c.field_margin_m),
                  (-c.field_margin_m, c.field_width_m+c.field_margin_m),
                  (-.2, c.max_height_m)]
        cost = 0.
        for axis, (lo, hi) in enumerate(bounds):
            d = max(0., lo-x[axis], x[axis]-hi)
            z = d / np.sqrt(max(P[axis, axis], 0.)+c.geometry_floor_m**2)
            cost += .5*z*z if z <= 2. else 2.*(z-1.)
        return float(cost*c.geometry_weight)

    def advance(self, x, P, dt, mode, switched, frame):
        event=bool(frame.get('motion_event_candidate',False))
        prior_P=P.copy()
        if event:
            # Event evidence opens maneuver uncertainty; a mode switch alone
            # no longer receives the previous unconditional 8m/s relaxation.
            B=np.vstack((np.eye(3)*dt,np.eye(3)))
            prior_P+=B@B.T*self.config.event_velocity_sigma**2
        xp, Pp, C = self.predict(x, prior_P, dt, mode, switched, frame.get('player_motion'))
        xf, Pf, ll = self.update(xp, Pp, frame['observations'])
        reasons = [] if np.isfinite(ll) else ['invalid_sigma_projection']
        c=self.config
        speed=float(np.linalg.norm(xf[3:]))
        acceleration=float(np.linalg.norm(xf[3:]-x[3:])/dt)
        displacement_speed=float(np.linalg.norm(xf[:3]-x[:3])/dt)
        correction=float(np.linalg.norm(xf[:3]-xp[:3]))
        kinematic_error=float(np.linalg.norm(xf[:3]-x[:3]-.5*(x[3:]+xf[3:])*dt))
        reasons.extend(self.state_violations(xf,mode))
        if mode==0 and switched and x[2]>c.landing_height_m:
            reasons.append('ground_transition_while_aloft')
        if speed>(c.ground_max_speed_mps if mode==0 else c.air_max_speed_mps):
            reasons.append('mode_speed_limit')
        if acceleration>(c.event_max_acceleration_mps2 if event else c.max_acceleration_mps2):
            reasons.append('acceleration_without_supported_event' if not event else 'event_acceleration_limit')
        if correction>c.max_position_correction_m:
            reasons.append('measurement_position_jump')
        if kinematic_error>c.max_kinematic_error_m:
            reasons.append('position_velocity_inconsistent')
        numerical = [r for r in reasons if r in ('invalid_sigma_projection', 'nonfinite_state', 'ground_transition_while_aloft')]
        camera_ll = ll
        geometry_penalty = dt*self.geometry_cost(xf, Pf, mode) if np.isfinite(xf).all() else np.inf
        if self.config.soft_physics:
            ll = -np.inf if numerical else ll-geometry_penalty
        elif reasons:
            ll = -np.inf
        # Posterior correction is a diagnostic, NOT another camera likelihood.
        pixel_error = []
        for o in frame['observations']:
            uv = self.project(o['camera_id'], xf[:3])
            if np.isfinite(uv).all():
                pixel_error.extend((uv-np.asarray(o['pixel_xy']))/c.pixel_sigma)
        measurement_badness = float(np.mean(np.square(pixel_error))) if pixel_error else 0.

        diagnostics=dict(speed_mps=speed,acceleration_mps2=acceleration,
            displacement_speed_mps=displacement_speed,measurement_correction_m=correction,
            kinematic_error_m=kinematic_error,event_candidate=event,physical_valid=not reasons,
            camera_log_likelihood=float(camera_ll),geometry_penalty=geometry_penalty,
            measurement_badness=measurement_badness,hard_rejection_reasons=numerical)
        return dict(x=xf,P=Pf,xp=xp,Pp=Pp,C=C,ll=ll,mode=mode,
            boundary=switched or event,timestamp_s=frame['timestamp_s'],
            rejection_reasons=reasons,diagnostics=diagnostics)

    def continuity_cost(self, previous, candidate, dt):
        """Independent process factor, never normalized by proposal covariance.

        An impulse may occur anywhere within this interval: accept either
        endpoint velocity or their interpolation. Position itself cannot jump.
        Heavy-tailed penalty keeps unlikely paths alive for offline comparison.
        """
        displacement=candidate['x'][:3]-previous['x'][:3]
        a=previous['x'][3:]*dt; b=candidate['x'][3:]*dt
        segment=b-a
        fraction=np.clip(np.dot(displacement-a,segment)/max(np.dot(segment,segment),1e-12),0.,1.)
        residual=float(np.linalg.norm(displacement-a-fraction*segment))
        elapsed=max(dt,candidate['timestamp_s']-previous.get('last_target_s',previous['timestamp_s']))
        # A gap permits motion uncertainty to grow. Proposal inflation is NOT
        # part of this scale; only the untouched parent posterior is used.
        sigma=np.sqrt(self.config.continuity_sigma_m**2*dt/.04 +
                      max(0.,np.linalg.eigvalsh(previous['P'][:3,:3]).max()) +
                      (self.config.reacquisition_velocity_sigma_mps*max(0.,elapsed-dt))**2)
        z=residual/max(sigma,1e-6)
        return float(.5*z*z if z<=3. else 3.*(z-1.5)),residual

    def state_violations(self,x,mode):
        if not np.isfinite(x).all():return ['nonfinite_state']
        c=self.config;m=c.field_margin_m;reasons=[]
        if not (-m<=x[0]<=c.field_length_m+m and -m<=x[1]<=c.field_width_m+m):
            reasons.append('outside_field')
        if not (-.2<=x[2]<=c.max_height_m):reasons.append('height_limit')
        if mode==0 and (abs(x[2])>.15 or abs(x[5])>1):reasons.append('ground_vertical_motion')
        return reasons

    def contact_proposal(self, old, mode, frames, k, event):
        """Offline proposal, not a measured 3D velocity or an extra likelihood.

        Position is continuous at the contact anchor. Future pixels propose a
        new velocity; path scoring consumes each frame's likelihood once.
        Fixed broad velocity covariance avoids treating fit curvature as an
        independent confident measurement. Beam scores remain approximate.
        """
        if mode==2:return None
        t0=frames[k-1]['timestamp_s'];c=self.config
        if abs(event['timestamp_s']-t0)>.06:return None
        if mode==0 and old['x'][2]>c.landing_height_m:return None
        samples=[]
        for f in frames[k:]:
            tau=f['timestamp_s']-t0
            if tau>c.contact_fit_window_s:break
            for o in f['observations']:samples.append((tau,o))
        if len({t for t,o in samples})<3:return None
        origin=old['x'][:3].copy()
        def trajectory(v,t):
            y=origin+v*t
            if mode==0:
                speed=np.linalg.norm(v[:2]);a=min(c.ground_deceleration_mps2,speed/max(t,1e-9))
                y[:2]-=.5*a*t*t*v[:2]/max(speed,1e-9);y[2]=origin[2]
            else:y[2]-=.5*c.gravity*t*t
            return y
        def residual(vv):
            v=np.r_[vv,0.] if mode==0 else vv
            values=[]
            for t,o in samples:
                uv=self.project(o['camera_id'],trajectory(v,t))
                values.extend((uv-np.asarray(o['pixel_xy']))/c.pixel_sigma if np.isfinite(uv).all() else [10000.,10000.])
            return np.asarray(values)
        size=2 if mode==0 else 3;limit=c.ground_max_speed_mps if mode==0 else c.air_max_speed_mps
        fit=least_squares(residual,np.clip(old['x'][3:3+size],-limit+.01,limit-.01),bounds=(-limit,limit),max_nfev=60,loss='soft_l1')
        error=float(np.sqrt(np.mean(residual(fit.x)**2))*c.pixel_sigma)
        if not fit.success or error>c.contact_fit_max_error_px:return None
        velocity=np.r_[fit.x,0.] if mode==0 else fit.x
        if np.linalg.norm(velocity)>limit:return None
        # A weakly observed monocular fit is retained only with broad uncertainty.
        proposal=old['x'].copy();proposal[3:]=velocity
        P=np.zeros((6,6));P[:3,:3]=old['P'][:3,:3]
        P[3:,3:]=np.eye(3)*c.contact_velocity_sigma**2
        return proposal,self.psd(P),dict(event_id=event['event_id'],timestamp_s=t0,
            velocity_before_mps=old['x'][3:].tolist(),velocity_after_mps=velocity.tolist(),
            delta_velocity_mps=float(np.linalg.norm(velocity-old['x'][3:])),
            proposal_fit_error_px=error,proposal_future_end_s=max(t for t,o in samples)+t0,
            camera_local_player_candidates=[p['track_id'] for e in event['evidence'] for p in e['player_candidates']],
            confirmed_contact=False,proposal_uses_future=True)

    @staticmethod
    def normalize(logp):
        logp = np.asarray(logp)
        if not np.isfinite(logp).any():
            raise ValueError('All hypotheses invalid; reinitialization required')
        w = np.exp(logp-np.max(logp)); return w/w.sum()

    def imm_step(self, bank, frame, dt):
        """Standard IMM conditioned on ONE measurement-origin history.

        This bank is diagnostic; its likelihood is not counted again in the
        conditional trajectory beam. Distinct association histories never mix.
        """
        mu=np.asarray(bank['probabilities']);T=self.transition(dt,frame.get('player_motion'))
        prior=mu@T;old=bank['states'];states=[];scores=[]
        for mode in range(3):
            if prior[mode]<=0:
                states.append(old[mode]);scores.append(-np.inf);continue
            weights=mu*T[:,mode]/prior[mode]
            mean=sum(w*np.asarray(q['x']) for w,q in zip(weights,old))
            covariance=sum(w*(np.asarray(q['P'])+np.outer(np.asarray(q['x'])-mean,np.asarray(q['x'])-mean)) for w,q in zip(weights,old))
            n=self.advance(mean,self.psd(covariance),dt,mode,False,frame)
            states.append(dict(x=n['x'].tolist(),P=n['P'].tolist()))
            scores.append(np.log(prior[mode])+n['ll'])
        valid=bool(np.isfinite(scores).any())
        return dict(probabilities=(self.normalize(scores) if valid else prior/prior.sum()).tolist(),
                    states=states,valid=valid,semantics='standard_IMM_given_association_history',
                    reused_as_beam_likelihood=False)

    def run(self, frames, x0, P0, initial_mode='ground'):
        if not (self.config.player_relationship and self.config.guard_player_candidates):
            return self._run(frames,x0,P0,initial_mode)
        # Sequential reference/candidate solves: same anchor, raw pixels, and
        # existing accepted physics. No second detector inference or worker.
        reference_engine=OfflineBallIMM(self.project,replace(self.config,player_relationship=False),project_many=self.project_many)
        reference=None
        try:reference=reference_engine._run(frames,x0,P0,initial_mode)
        except ValueError:pass
        try:candidate=self._run(frames,x0,P0,initial_mode)
        except ValueError as error:
            if reference is None:raise
            self.trace=reference_engine.trace
            reference['player_candidate_audit']=dict(accepted=False,reason='candidate_failed',failure=str(error))
            return reference
        if reference is None:
            quality=trajectory_quality(self.project,frames,candidate['frames'],self.config.pixel_sigma)
            accepted=not any(r['acceptance_flags'] for r in quality)
            if not accepted:raise ValueError('Player-only solution fails absolute quality checks')
            candidate['player_candidate_audit']=dict(accepted=True,reason='reference_failed_candidate_quality_passed')
            return candidate
        audit=self.player_candidate_audit(frames,reference['frames'],candidate['frames'])
        if audit['accepted']:
            candidate['player_candidate_audit']=audit
            return candidate
        self.trace=reference_engine.trace
        reference['player_candidate_audit']=audit
        return reference

    def player_candidate_audit(self,frames,reference,candidate):
        """Conservative offline acceptance, not a calibrated accuracy claim.

        Different subsets are not rewarded by selected-pixel mean alone. The
        same raw observations, local consistency, and maximum step are checked.
        """
        def metrics(rows):
            quality=trajectory_quality(self.project,frames,rows,self.config.pixel_sigma)
            steps=[float(np.linalg.norm(np.asarray(b['smoothed_x'])[:3]-a['smoothed_x'][:3])) for a,b in zip(rows,rows[1:])]
            continuity=[];continuity_excess=[]
            for k,(a,b) in enumerate(zip(rows,rows[1:]),1):
                xa=np.asarray(a['smoothed_x']);xb=np.asarray(b['smoothed_x']);dt=frames[k]['timestamp_s']-frames[k-1]['timestamp_s']
                delta=xb[:3]-xa[:3];v0=xa[3:]*dt;segment=(xb[3:]-xa[3:])*dt
                fraction=np.clip(np.dot(delta-v0,segment)/max(np.dot(segment,segment),1e-12),0.,1.)
                residual=float(np.linalg.norm(delta-v0-fraction*segment))
                continuity.append(residual)
                # Compare excess over ordinary process noise, not tiny
                # numerical differences against a stationary reference.
                scale=self.config.continuity_sigma_m*np.sqrt(dt/.04)
                continuity_excess.append(max(0.,residual/max(scale,1e-9)-3.))
            return dict(flagged_frames=sum(bool(r['acceptance_flags']) for r in quality),
                excluded_observations=sum(len(r.get('excluded_observation_ids',[])) for r in rows),
                max_step_m=max(steps,default=0.),max_position_velocity_residual_m=max(continuity,default=0.),max_continuity_excess_sigma=max(continuity_excess,default=0.),player_frames=sum(r['mode']=='player' for r in rows))
        before=metrics(reference);after=metrics(candidate);reasons=[]
        if after['flagged_frames']>before['flagged_frames']:reasons.append('more_quality_violations')
        if after['excluded_observations']>before['excluded_observations']:reasons.append('more_excluded_observations')
        if after['max_continuity_excess_sigma']>before['max_continuity_excess_sigma']+.25:reasons.append('larger_unexplained_position_jump')
        improved=(after['flagged_frames']<before['flagged_frames'] or after['excluded_observations']<before['excluded_observations']
                  or after['max_continuity_excess_sigma']<before['max_continuity_excess_sigma']-.25)
        if not improved:reasons.append('no_demonstrated_consistency_gain')
        if not after['player_frames']:reasons.append('player_not_selected')
        return dict(accepted=not reasons,reasons=reasons,before=before,after=after,
                    semantics='same-input offline consistency guard, not independent 3D truth')

    def _run(self, frames, x0, P0, initial_mode='ground'):

        """First frame is the posterior anchor: do not apply its pixels again.

        Beam remains through subsequent stereo frames so future evidence can
        rank monocular histories. Standard IMM moments are diagnostics only.
        """
        if not frames:
            raise ValueError('Empty segment')
        times = np.array([f['timestamp_s'] for f in frames])
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('Timestamps must strictly increase')
        for f in frames:
            cams = [o['camera_id'] for o in f['observations']]
            if len(cams) != len(set(cams)):
                raise ValueError('One ball observation per camera required')
            for o in f['observations']:
                if np.asarray(o['pixel_xy']).shape != (2,) or not np.isfinite(o['pixel_xy']).all():
                    raise ValueError('Invalid pixel measurement')
            pm = f.get('player_motion')
            if pm is not None:
                if np.asarray(pm['velocity_mps']).shape != (3,) or np.asarray(pm['velocity_covariance']).shape != (3,3):
                    raise ValueError('Player mode needs metric velocity and covariance')
        x0 = np.asarray(x0, float); P0 = self.psd(np.asarray(P0, float))
        if x0.shape != (6,) or P0.shape != (6,6):
            raise ValueError('Expected six-dimensional posterior anchor')
        mode = self.modes.index(initial_mode)
        anchor = dict(x=x0, P=P0, xp=x0, Pp=P0, C=P0, ll=0., mode=mode,
                      boundary=True, timestamp_s=float(times[0]), family_id="continuation",
                      family_birth=float(times[0]), badness=0., evidence_count=0,
                      association_root='anchor',association_history=[],conflict_id=None,
                      used_observation_ids=[observation_id(frames[0],o) for o in frames[0]['observations']],excluded_observation_ids=[])
        beam = [dict(score=0., node=0)]
        nodes = [dict(anchor, parent=None)]
        if self.config.player_relationship:
            nodes[0]['player_relationship']=frames[0].get('relationship_anchor') or update_relationship(None,frames[0])
        mu = np.zeros(3); mu[mode] = 1
        if self.config.association_imm:
            nodes[0]['association_imm']=dict(probabilities=mu.tolist(),states=[dict(x=x0.tolist(),P=P0.tolist()) for _ in range(3)],valid=True)
        states = [(x0.copy(), P0.copy()) for _ in range(3)]
        history = [dict(timestamp_s=float(times[0]), probabilities=mu.tolist())]
        self.trace = dict(nodes=nodes, history=history, failure=None, rejected_by_frame=[], pruning=[])
        for k in range(1, len(frames)):
            f = frames[k]; dt = times[k]-times[k-1]
            T = self.transition(dt, f.get('player_motion'))
            prior = mu@T; next_states=[]; logps=[]
            if not self.config.measurement_selection:
                # True IMM mixing includes between-component covariance.
                for i in range(3):
                    if prior[i] <= 0:
                        next_states.append(states[i]); logps.append(-np.inf); continue
                    mix = mu*T[:,i]/prior[i]
                    xm = sum(a*s[0] for a,s in zip(mix, states))
                    Pm = sum(a*(s[1]+np.outer(s[0]-xm,s[0]-xm)) for a,s in zip(mix,states))
                    Pm[3:,3:] += np.eye(3)*(1-mix[i])*self.config.transition_velocity_sigma**2
                    n = self.advance(xm, Pm, dt, i, False, f)
                    next_states.append((n['x'],n['P'])); logps.append(np.log(prior[i])+n['ll'])
                imm_valid = bool(np.isfinite(logps).any())
                mu = self.normalize(logps) if imm_valid else prior/prior.sum()
                states=next_states
            else:
                imm_valid=False  # conditional beam diagnostics below, no contaminated global Gaussian
            candidates=[]; rejected_trials=[]
            contact=f.get('contact_event')
            for path in beam:
                old=nodes[path['node']]
                branch_frame=f
                if self.config.player_relationship:
                    pm=motion_proposal(old.get('player_relationship'),f,old['x'],self.project,dt,
                                       preferred=old.get('player_motion') if old['mode']==2 else None,
                                       support_plane='ground' if old['mode']==0 or (old.get('player_motion') or {}).get('support_plane')=='ground' else None)
                    branch_frame=dict(f,player_motion=pm)
                branch_T=self.transition(dt,branch_frame.get('player_motion'))
                for subset_frame,association in subsets(branch_frame,self.config.measurement_selection,self.config.target_measurement_prior):
                    association,clutter_tracks=correlated_clutter(f,association,old.get('clutter_tracks',{}),tracklet_prior=self.config.clutter_tracklet_prior) if self.config.measurement_selection else (association,{})
                    association_bank=self.imm_step(old['association_imm'],subset_frame,dt) if self.config.association_imm else None
                    for i in range(3):
                        if branch_T[old['mode'],i] <= 0:continue
                        ordinary=dict(subset_frame,motion_event_candidate=False) if contact else subset_frame
                        n=self.advance(old['x'],old['P'],dt,i,i!=old['mode'],ordinary)
                        n.update(transition_kind='continuation',family_id=old.get('family_id','continuation'),family_birth=old.get('family_birth',times[0]))
                        variants=[(n,0.)]
                        if contact and (subset_frame['observations'] or not f['observations']):
                            # Proposal uses only this association's cameras; never
                            # pull a CAM1-only proposal toward an excluded cam2.
                            cams={o['camera_id'] for o in subset_frame['observations']} if f['observations'] else {o['camera_id'] for q in frames[k:] for o in q['observations']}
                            proposal_frames=frames if not self.config.measurement_selection else [dict(q,observations=[o for o in q['observations'] if o['camera_id'] in cams]) for q in frames]
                            proposal=self.contact_proposal(old,i,proposal_frames,k,contact)
                            if proposal is not None:
                                xx,PP,metadata=proposal
                                impulse=self.advance(xx,PP,dt,i,False,dict(subset_frame,motion_event_candidate=False))
                                impulse.update(boundary=True,transition_kind='player_contact_impulse',contact=metadata,
                                    family_id=contact['event_id']+':'+self.modes[i],family_birth=float(times[k]))
                                variants.append((impulse,self.config.contact_branch_penalty))
                        if self.config.measurement_selection and subset_frame['observations']:
                            cameras={o['camera_id'] for o in subset_frame['observations']}
                            supported=cameras.intersection(f.get('reacquisition_cameras',[]))
                            returning=cameras.intersection(f.get('returned_cameras',[]))
                            due=times[k]-old.get('last_reacquisition_s',-1e9)>=self.config.family_protection_s
                            if supported and due and (returning or old.get('target_miss_count',0)>=3):
                                # Keep the ordinary/clutter alternatives too. A
                                # coherent returning track may mean stale motion,
                                # not a false detection. No mean teleportation.
                                recovery_P=old['P'].copy()
                                recovery_P[:3,:3]+=np.eye(3)*self.config.reacquisition_position_sigma_m**2
                                recovery_P[3:,3:]+=np.eye(3)*self.config.reacquisition_velocity_sigma_mps**2
                                recovery=self.advance(old['x'],recovery_P,dt,i,i!=old['mode'],dict(subset_frame,motion_event_candidate=False))
                                recovery.update(boundary=True,transition_kind='measurement_reacquisition',
                                                family_id=f'reacquire:{times[k]:.9f}:{i}',family_birth=float(times[k]),
                                                last_reacquisition_s=float(times[k]))
                                variants.append((recovery,self.config.reacquisition_log_penalty))
                        for n,penalty in variants:
                            if self.config.measurement_selection and n.get('transition_kind')=='measurement_reacquisition':
                                continuity,residual=self.continuity_cost(old,n,dt)
                                penalty+=continuity
                                n['diagnostics']['continuity_penalty']=continuity
                                n['diagnostics']['continuity_residual_m']=residual
                            n['last_target_s']=float(times[k]) if subset_frame['observations'] else old.get('last_target_s',float(times[0]))
                            if self.config.player_relationship:
                                n['player_relationship']=update_relationship(old.get('player_relationship'),subset_frame)
                                n['player_motion']=branch_frame.get('player_motion') if i==2 else None
                            if association_bank is not None:n['association_imm']=association_bank
                            n.update(association)
                            n['clutter_tracks']=clutter_tracks
                            n.setdefault('last_reacquisition_s',old.get('last_reacquisition_s',-1e9))
                            n['target_miss_count']=0 if subset_frame['observations'] else old.get('target_miss_count',0)+int(bool(f['observations']))
                            conflict=f.get('conflict_id')
                            new_conflict=conflict is not None and conflict!=old.get('conflict_id')
                            n['conflict_id']=conflict or old.get('conflict_id')
                            n['conflict_start_s']=f.get('conflict_start_s') if new_conflict else old.get('conflict_start_s')
                            n['association_root']=association['association_family'] if new_conflict else old.get('association_root','anchor')
                            n['association_history']=old.get('association_history',[])+[association['association_family']]
                            n.update(update_conflict_evidence(old,subset_frame,n['diagnostics']['measurement_badness'],self.config.persistent_badness,dt,self.config.evidence_tau_s))
                            n['evidence_count']=old.get('evidence_count',0)+int(bool(subset_frame['observations']))
                            association_score=association['association_logprior']+association['clutter_loglik']
                            score=path['score']+np.log(branch_T[old['mode'],i])+n['ll']-penalty+association_score
                            if np.isfinite(score):candidates.append((score,n,path['node']))
                            else:
                                rejected_trials.append(dict(parent=path['node'],mode=self.modes[i],association_family=n['association_family'],
                                    transition_kind=n['transition_kind'],**{key:n[key] for key in ('x','xp','Pp','rejection_reasons','diagnostics')}))
            self.trace['rejected_by_frame'].append(dict(timestamp_s=float(times[k]),trials=rejected_trials))
            if not candidates:
                self.trace['failure']=dict(index=k,timestamp_s=float(times[k]),trials=rejected_trials,previous_beam=beam)
                raise ValueError('Beam exhausted; reinitialization required')
            candidates.sort(key=lambda a:-a[0])
            # Statistical pruning needs accumulated evidence AND a better rival.
            kept=[]
            for candidate in candidates:
                score,n,parent=candidate
                age=times[k]-n['family_birth']
                reject=(self.config.soft_physics and bool(f['observations'])
                        and age>self.config.family_protection_s and n.get('bad_count',0)>=3
                        and n.get('bad_since') is not None and times[k]-n['bad_since']>=self.config.evidence_min_span_s
                        and n['badness']>self.config.persistent_badness
                        and candidates[0][0]-score>self.config.prune_score_gap)
                if reject:
                    self.trace['pruning'].append(dict(timestamp_s=float(times[k]),family_id=n['family_id'],reason='persistent_inconsistency',score_gap=float(candidates[0][0]-score)))
                else: kept.append(candidate)
            candidates=kept
            chosen=[]
            if self.config.measurement_selection:
                # Reserve genuinely different pre-conflict histories, not only
                # many descendants of one contaminated node.
                keys=[]
                for _,n,_ in candidates:
                    start=n.get('conflict_start_s')
                    if start is not None and times[k]-start<=self.config.association_protection_s:
                        key=(n['association_root'],n['mode'])
                        if key not in keys:keys.append(key)
                for key in keys:
                    j=next(j for j,(_,n,_) in enumerate(candidates) if (n['association_root'],n['mode'])==key)
                    if len(chosen)<self.config.beam_width:chosen.append(j)
            protected={n['family_id'] for _,n,_ in candidates
                       if times[k]-n['family_birth']<=self.config.family_protection_s}
            for family in sorted(protected):
                match=next(j for j,candidate in enumerate(candidates) if candidate[1]['family_id']==family)
                if match not in chosen and len(chosen)<self.config.beam_width:chosen.append(match)
            for i in range(3):
                match=next((j for j,candidate in enumerate(candidates) if candidate[1]['mode']==i),None)
                if match is not None and match not in chosen and len(chosen)<self.config.beam_width:chosen.append(match)
            chosen += [j for j in range(len(candidates)) if j not in chosen][:self.config.beam_width-len(chosen)]
            for j,(_,n,_) in enumerate(candidates):
                if j not in chosen:
                    self.trace['pruning'].append(dict(timestamp_s=float(times[k]),family_id=n['family_id'],reason='capacity_prune'))
            beam=[]
            for j in chosen:
                score,n,parent=candidates[j]; nodes.append(dict(n,parent=parent))
                beam.append(dict(score=float(score),node=len(nodes)-1))
            if not imm_valid:
                # Mixed Gaussian can fail even when conditional paths survive.
                # Explicitly reseed diagnostics from surviving mode paths.
                for i in range(3):
                    survivors=[p for p in beam if nodes[p['node']]['mode']==i]
                    if survivors:
                        n=nodes[max(survivors,key=lambda p:p['score'])['node']]
                        states[i]=(n['x'].copy(),n['P'].copy())
                scores=[max((p['score'] for p in beam if nodes[p['node']]['mode']==i),default=-np.inf) for i in range(3)]
                mu=self.normalize(scores)
            history.append(dict(timestamp_s=float(times[k]),probabilities=mu.tolist(),imm_reseeded=not imm_valid,
                states=[dict(x=s[0].tolist(),P=s[1].tolist()) for s in states],
                beam=[dict(p,mode=self.modes[nodes[p['node']]['mode']]) for p in beam],
                diagnostic_kind='conditional_beam_marginals' if self.config.measurement_selection else 'IMM',
                unique_measurement_histories=len({tuple(nodes[p['node']].get('association_history',[])) for p in beam})))
        best=max(beam,key=lambda b:b['score']); chain=[]; idx=best['node']
        while idx is not None:
            chain.append(nodes[idx]); idx=nodes[idx]['parent']
        chain.reverse()
        selected_inputs=selected_frames(frames,chain)
        smooth=[(n['x'].copy(),n['P'].copy()) for n in chain]
        for k in range(len(chain)-2,-1,-1):
            following=chain[k+1]
            if following['boundary']: continue  # no smoothing across unknown impulse
            D=np.linalg.solve(following['Pp'],following['C'].T).T
            x,P=smooth[k+1]; n=chain[k]
            smooth[k]=(n['x']+D@(x-following['xp']),
                       self.psd(n['P']+D@(P-following['Pp'])@D.T))
        # Smoothing may violate constraints even when the forward path was valid.
        # Fall back by entire motion segment, not pointwise (which creates jumps).
        smooth_fallback=set();begin=0
        for end in range(1,len(chain)+1):
            if end<len(chain) and not chain[end]['boundary']:continue
            invalid=False
            for j in range(begin,end):
                xx=smooth[j][0]
                invalid |= bool(self.state_violations(xx,chain[j]['mode']))
                invalid |= np.linalg.norm(xx[3:])>(self.config.ground_max_speed_mps if chain[j]['mode']==0 else self.config.air_max_speed_mps)
                if j>begin:
                    dt=times[j]-times[j-1];prev=smooth[j-1][0]
                    invalid |= np.linalg.norm(xx[3:]-prev[3:])/dt>self.config.max_acceleration_mps2
                    invalid |= np.linalg.norm(xx[:3]-prev[:3]-.5*(prev[3:]+xx[3:])*dt)>self.config.max_kinematic_error_m
            if self.config.soft_physics:
                def objective(values):
                    total=0.
                    for j in range(begin,end):
                        xx,PP=values[j]
                        if not np.isfinite(xx).all():return np.inf
                        dt=times[j]-times[j-1] if j else 0.
                        total+=dt*self.geometry_cost(xx,PP,chain[j]['mode'])
                        for o in selected_inputs[j]['observations']:
                            uv=self.project(o['camera_id'],xx[:3])
                            if not np.isfinite(uv).all():return np.inf
                            total+=.5*float(np.sum(((uv-o['pixel_xy'])/self.config.pixel_sigma)**2))
                    return total
                forward=[(n['x'],n['P']) for n in chain]
                invalid=objective(smooth)>objective(forward)+.5*sum(len(frames[j]["observations"]) for j in range(begin,end))
            if invalid:
                for j in range(begin,end):
                    smooth[j]=(chain[j]['x'].copy(),chain[j]['P'].copy());smooth_fallback.add(j)
            begin=end
        rows=[]
        for k,(n,(x,P)) in enumerate(zip(chain,smooth)):
            sigma=float(np.sqrt(np.linalg.eigvalsh(P[:3,:3]).max()))
            rows.append(dict(timestamp_s=float(times[k]),mode=self.modes[n['mode']],
                filtered_x=n['x'].tolist(),smoothed_x=x.tolist(),smoothed_P=P.tolist(),
                position_sigma_m=sigma,uncertain=sigma>self.config.max_position_sigma_m,
                observations=len(frames[k]['observations']),event_boundary=n['boundary'],
                association_imm=n.get('association_imm'),player_relationship=n.get('player_relationship'),player_motion=n.get('player_motion'),
                transition_kind=n.get('transition_kind','anchor'),contact=n.get('contact'),diagnostics=n.get('diagnostics'),smoothing_fallback=k in smooth_fallback,
                association_family=n.get('association_family','ANCHOR'),used_observation_ids=n.get('used_observation_ids',[]),
                excluded_observation_ids=n.get('excluded_observation_ids',[]),association_root=n.get('association_root'),
                conflict_id=n.get('conflict_id'),association_logprior=n.get('association_logprior',0.),clutter_loglik=n.get('clutter_loglik',0.),
                family_id=n.get('family_id'),solution_status='provisional' if sigma>self.config.max_position_sigma_m else 'resolved',
                source='imm_urts',solution_revision=0,evidence_until_s=float(times[-1])))
        def serial(n):
            if isinstance(n,np.ndarray):return serial(n.tolist())
            if isinstance(n,dict):return {k:serial(v) for k,v in n.items()}
            if isinstance(n,(list,tuple)):return [serial(v) for v in n]
            if isinstance(n,(float,np.floating)) and not np.isfinite(n):return None
            return n
        return dict(frames=rows,imm_history=history,hypothesis_nodes=[serial(n) for n in nodes] if self.config.serialize_hypotheses else nodes,
                    pruning=self.trace['pruning'],rejected_by_frame=serial(self.trace['rejected_by_frame']) if self.config.serialize_hypotheses else self.trace['rejected_by_frame'],final_beam=beam,selected_score=best['score'],
                    limitations=['approximate bounded beam','legacy z=0 ground convention',
                                 'camera-local player relationship; ownership unverified','no drag or Magnus'])
