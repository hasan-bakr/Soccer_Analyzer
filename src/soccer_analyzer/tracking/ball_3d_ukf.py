"""Pixel-observation UKF; physical state uses positive-up height in metres.

Projection is injected to keep camera conventions out of the filter. Stereo seeds
initialize/reacquire only: they are never corrected in addition to their pixels.
"""
from dataclasses import dataclass
from collections import deque
import numpy as np

@dataclass(frozen=True)
class BallUKFConfig:
    gravity: float = 9.81
    min_confidence: float = .4
    pixel_sigma: float = 12.  # includes imperfect calibration; not detector confidence
    innovation_gate: float = 16.
    acceleration_sigma: float = 8.
    max_prediction_s: float = .6
    max_monocular_s: float = 1.2
    max_position_sigma_m: float = 3.
    max_height_m: float = 7.5
    field_length_m: float = 42.
    field_width_m: float = 23.3
    wall_bounds_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    init_samples: int = 4
    init_span_s: float = .10
    seed_window_s: float = .35
    max_speed_mps: float = 50.
    airborne_height_m: float = .35
    maneuver_confidence: float = .80
    maneuver_samples: int = 3
    maneuver_max_gap_s: float = .08
    maneuver_max_anchor_px: float = 150.
    maneuver_min_pixel_speed: float = 80.
    maneuver_max_pixel_speed: float = 6000.
    maneuver_fit_error_px: float = 15.
    maneuver_velocity_sigma: float = 12.
    maneuver_cooldown_s: float = .20

class Ball3DUKF:
    def __init__(self, project, config=None, *, project_many=None):
        self.project_many = project_many
        self.project=project; self.config=config or BallUKFConfig()
        self.x=None; self.P=None; self.time=None
        self.last_real=None; self.last_stereo=None; self.seeds=deque()
        self.airborne=False
        self.maneuver_history={};self.last_maneuver=None
        # Positive unscented weights avoid cancellation around constrained dynamics.
        self.w=np.r_[0.,np.full(12,1/12)]
        self.wc=self.w.copy();self.wc[0]=2.

    @staticmethod
    def _psd(P):
        P=(P+P.T)/2
        v,U=np.linalg.eigh(P)
        return (U*np.maximum(v,1e-8))@U.T

    def _sigma(self):
        L=np.linalg.cholesky(self._psd(self.P)*6)
        return np.vstack([self.x,self.x+L.T,self.x-L.T])

    def _motion(self,x,dt):
        y=x.copy();y[:3]+=x[3:]*dt
        if self.airborne:
            y[2]-=.5*self.config.gravity*dt*dt;y[5]-=self.config.gravity*dt
        else:y[2]=0.;y[5]=0.
        return y

    def _predict(self,dt):
        sig=np.array([self._motion(x,dt) for x in self._sigma()])
        self.x=self.w@sig;d=sig-self.x
        G=np.vstack([np.eye(3)*dt*dt/2,np.eye(3)*dt])
        self.P=self._psd((d.T*self.wc)@d+G@G.T*self.config.acceleration_sigma**2+np.eye(6)*1e-6)
        # Unknown contact: stop downward motion, do not invent an unseen bounce.
        if self.x[2]<0:
            self.x[2]=0.;self.x[5]=max(0.,self.x[5]);self.airborne=False
            self.P[2,2]+=.04;self.P[5,5]+=1.

    def _measurement(self, obs, cache):
        key = tuple(o['camera_id'] for o in obs)
        if key in cache:
            return cache[key]
        sig = self._sigma()
        if self.project_many is None:
            pix = np.array([np.concatenate([self.project(c, x[:3]) for c in key]) for x in sig])
        else:
            pix = np.concatenate([self.project_many(c, sig[:, :3]) for c in key], axis=1)
        if not np.isfinite(pix).all():
            return float('inf')
        mean = self.w @ pix
        dp = pix - mean
        dx = sig - self.x
        R = np.diag(np.repeat([(self.config.pixel_sigma * (2-float(o['confidence'])))**2 for o in obs], 2))
        S = self._psd((dp.T * self.wc) @ dp + R)
        residual = np.concatenate([o['pixel_xy'] for o in obs]) - mean
        distance = float(residual @ np.linalg.solve(S, residual))
        cache[key] = (distance, S, residual, dx, dp)
        return cache[key]

    def _maneuver_candidate(self,t,obs,stereo_seed):
        """Require an anchored, high-score temporal path before relaxing motion.

        A detector score is not a probability of correctness. A coherent false
        positive may still pass; all relaxations are logged and pixel-gated again.
        """
        c=self.config;present={o['camera_id'] for o in obs}
        for cam in list(self.maneuver_history):
            if cam not in present:self.maneuver_history.pop(cam,None)
        if self.last_maneuver is not None and t-self.last_maneuver<c.maneuver_cooldown_s:
            return None
        ready=[]
        for o in obs:
            cam=o['camera_id'];pix=np.asarray(o['pixel_xy'],float)
            if o['confidence']<c.maneuver_confidence:
                self.maneuver_history.pop(cam,None);continue
            measurement = self._measurement([o], {})
            distance = measurement[0] if isinstance(measurement, tuple) else measurement
            if distance<=c.innovation_gate:
                self.maneuver_history.pop(cam,None);continue
            hist=self.maneuver_history.setdefault(cam,deque(maxlen=c.maneuver_samples))
            if hist:
                dt=t-hist[-1][0]
                speed=np.linalg.norm(pix-hist[-1][1])/dt
                if dt>c.maneuver_max_gap_s or speed>c.maneuver_max_pixel_speed:hist.clear()
            if not hist:
                expected=self.project(cam,self.x[:3])
                if not np.isfinite(expected).all() or np.linalg.norm(pix-expected)>c.maneuver_max_anchor_px:continue
            hist.append((t,pix))
            if len(hist)<c.maneuver_samples:continue
            ts=np.array([tt-t for tt,_ in hist]);ys=np.array([p for _,p in hist])
            A=np.c_[np.ones(len(ts)),ts];fit=np.linalg.lstsq(A,ys,rcond=None)[0]
            error=float(np.max(np.linalg.norm(ys-A@fit,axis=1)))
            speed=float(np.linalg.norm(fit[1]))
            if error<=c.maneuver_fit_error_px and c.maneuver_min_pixel_speed<=speed<=c.maneuver_max_pixel_speed:
                ready.append(dict(camera_id=cam,span_s=float(-ts[0]),pixel_speed=speed,fit_error_px=error,confidence=o['confidence']))
        if not ready:return None
        # Stereo geometry is supporting evidence only; pixels remain the sole update.
        stereo_support=bool(stereo_seed is not None and len(obs)==2 and all(o['confidence']>=c.maneuver_confidence for o in obs))
        return dict(reason='coherent_high_confidence_motion',candidates=ready,stereo_support=stereo_support)

    def _gate(self,valid):
        accepted=[];rejected=[];cache={}
        for o in valid:
            measurement = self._measurement([o], cache)
            d = measurement[0] if isinstance(measurement, tuple) else measurement
            if d<=self.config.innovation_gate:accepted.append(o)
            else:rejected.append(dict(camera_id=o['camera_id'],reason='pixel_innovation_gate',mahalanobis_squared=d))
        if len(accepted)==2:
            joint = self._measurement(accepted, cache)
            distance = joint[0] if isinstance(joint, tuple) else joint
            if distance > 2*self.config.innovation_gate:
                rejected.extend(dict(camera_id=o['camera_id'],reason='joint_inconsistency') for o in accepted)
                accepted=[]
        measurement = cache[tuple(o['camera_id'] for o in accepted)] if accepted else None
        return accepted,rejected,measurement

    def _seed(self,t,xyz):
        c=self.config
        if xyz is None:return False
        z=np.asarray(xyz,float)
        if z.shape!=(3,) or not np.isfinite(z).all() or not (-.2<=z[2]<=c.max_height_m):return False
        if not (0<=z[0]<=c.field_length_m and 0<=z[1]<=c.field_width_m):return False
        z=z.copy();z[2]=max(0.,z[2])
        if self.seeds and (t-self.seeds[-1][0]>.15 or np.linalg.norm(z-self.seeds[-1][1])>c.max_speed_mps*(t-self.seeds[-1][0])+.2):self.seeds.clear()
        self.seeds.append((t,z))
        while self.seeds and t-self.seeds[0][0]>c.seed_window_s:self.seeds.popleft()
        if len(self.seeds)<c.init_samples or t-self.seeds[0][0]<c.init_span_s:return False
        ts=np.array([s-t for s,_ in self.seeds]);zs=np.array([p for _,p in self.seeds])
        airborne=np.median(zs[:,2])>c.airborne_height_m
        fitzs=zs.copy()
        if airborne:fitzs[:,2]+=.5*c.gravity*ts**2
        A=np.c_[np.ones(len(ts)),ts];coef=np.linalg.lstsq(A,fitzs,rcond=None)[0]
        residual=fitzs-A@coef
        if np.max(np.linalg.norm(residual,axis=1))>.5 or np.linalg.norm(coef[1])>c.max_speed_mps:return False
        self.x=np.r_[coef[0],coef[1]];self.airborne=bool(airborne)
        if not airborne:self.x[2]=self.x[5]=0.
        variance=np.maximum(np.var(residual,axis=0),.04)
        self.P=np.diag(np.r_[variance, np.maximum(variance/(np.var(ts)*len(ts)),1.)])
        self.last_real=self.last_stereo=t
        return True

    def step(self,t,observations,stereo_seed=None):
        t=float(t);c=self.config
        if not np.isfinite(t) or (self.time is not None and t<=self.time):raise ValueError('Timestamps must increase')
        valid=[];rejected=[]
        for o in observations:
            p=np.asarray(o.get('pixel_xy',[]),float)
            if p.shape==(2,) and np.isfinite(p).all() and np.isfinite(o.get('confidence',np.nan)) and o['confidence']>=c.min_confidence:valid.append(o)
            else:rejected.append(dict(camera_id=o.get('camera_id'),reason='invalid_or_low_confidence'))
        if len(set(o['camera_id'] for o in valid))!=len(valid):raise ValueError('One detection per camera')
        if len(valid)!=2:stereo_seed=None
        if self.x is not None:self._predict(t-self.time)
        self.time=t;used=[];initialized=False;boundary=[];motion_event=None
        stale=self.x is None or t-self.last_real>c.max_prediction_s or t-self.last_stereo>c.max_monocular_s
        if stale:
            self.maneuver_history.clear()
            initialized=self._seed(t,stereo_seed)
            if initialized:used=valid
        else:
            # Test a possible airborne model, but commit it only if BOTH pixels
            # pass individual and joint gates. A rejected pair cannot change mode.
            old_P=self.P.copy();old_airborne=self.airborne
            proposed_airborne=bool(stereo_seed is not None and stereo_seed[2]>c.airborne_height_m and not self.airborne)
            if proposed_airborne:
                self.airborne = True
                self.P[0, 0] += 1.5
                self.P[1, 1] += 1.5
                self.P[2, 2] += 2.0
                self.P[3, 3] += c.maneuver_velocity_sigma ** 2
                self.P[4, 4] += c.maneuver_velocity_sigma ** 2
                self.P[5, 5] += max(25.0, c.maneuver_velocity_sigma ** 2)
            accepted,gate_rejected,measurement=self._gate(valid)
            if proposed_airborne and len(accepted)!=2:
                self.P=old_P;self.airborne=old_airborne
                accepted,gate_rejected,measurement=self._gate(valid)
            maneuver=self._maneuver_candidate(t,valid,stereo_seed)
            if maneuver is not None:
                saved_P=self.P.copy()
                span=max(o['span_s'] for o in maneuver['candidates'])+.04
                active=np.diag([1.,1.,float(self.airborne)])
                B=np.vstack([active*span,active])
                self.P=self._psd(self.P+B@B.T*c.maneuver_velocity_sigma**2)
                trial,trial_rejected,trial_measurement=self._gate(valid)
                candidate_cams={o['camera_id'] for o in maneuver['candidates']}
                if any(o['camera_id'] in candidate_cams for o in trial):
                    accepted,gate_rejected,measurement=trial,trial_rejected,trial_measurement
                    self.last_maneuver=t;self.maneuver_history.clear()
                    motion_event=dict(maneuver,accepted=True)
                else:
                    self.P=saved_P;motion_event=dict(maneuver,accepted=False)
            rejected.extend(gate_rejected)
            if accepted:
                _, S, residual, dx, dp = measurement
                cross = (dx.T * self.wc) @ dp
                gain = np.linalg.solve(S, cross.T).T
                self.x += gain @ residual
                self.P = self._psd(self.P - gain @ S @ gain.T)
                used=accepted;self.last_real=t
                if len(accepted)==2 and stereo_seed is not None:self.last_stereo=t
            self.seeds.clear()
        if self.x is not None:
            if c.wall_bounds_xy is not None:
                (x_lo, x_hi), (y_lo, y_hi) = c.wall_bounds_xy
                axis_bounds = [(x_lo, x_hi), (y_lo, y_hi), (0.0, c.max_height_m)]
            else:
                axis_bounds = [(0.0, c.field_length_m), (0.0, c.field_width_m), (0.0, c.max_height_m)]
            for axis, (lo, hi) in enumerate(axis_bounds):
                if not lo <= self.x[axis] <= hi:
                    boundary.append(axis)
                    self.x[axis] = np.clip(self.x[axis], lo, hi)
                    if (self.x[axis] == lo and self.x[axis + 3] < 0) or (self.x[axis] == hi and self.x[axis + 3] > 0):
                        self.x[axis + 3] = 0.0
                    self.P[axis, axis] += .04
            sigma=float(np.sqrt(np.linalg.eigvalsh(self.P[:3,:3]).max()))
            visible=t-self.last_real<=c.max_prediction_s and t-self.last_stereo<=c.max_monocular_s and sigma<=c.max_position_sigma_m
        else:sigma=None;visible=False
        return dict(motion_event=motion_event,maneuver_candidates={cam:len(hist) for cam,hist in self.maneuver_history.items() if hist},timestamp_s=t,status=('initialized' if initialized else 'observed_both' if len(used)==2 else 'observed_single' if used else 'predicted') if visible else 'missing',xyz_m=self.x[:3].tolist() if visible else None,xy_m=self.x[:2].tolist() if visible else None,velocity_mps=self.x[3:].tolist() if visible else None,position_sigma_m=sigma,mode='airborne' if self.airborne else 'ground',real_observation=bool(used),used_cameras=[o['camera_id'] for o in used],rejected=rejected,boundary_axes=boundary,gap_since_real_s=None if self.last_real is None else t-self.last_real,gap_since_stereo_s=None if self.last_stereo is None else t-self.last_stereo)
