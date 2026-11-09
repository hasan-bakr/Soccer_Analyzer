"""Observation-driven bird's-eye ball tracking. No stereo/height or synthetic measurements."""
from dataclasses import dataclass
from collections import deque
import math
import numpy as np

@dataclass(frozen=True)
class BirdseyeConfig:
    field_length_m: float = 42.
    field_width_m: float = 23.3
    max_observation_boundary_error_m: float = .35
    goal_mouth_y_min_m: float = 9.4
    goal_mouth_y_max_m: float = 13.9
    min_confidence: float = .40
    agreement_m: float = 1.50
    measurement_sigma_m: float = .35
    acceleration_sigma_mps2: float = 12.
    moving_acceleration_sigma_mps2: float = 35.
    stationary_acceleration_sigma_mps2: float = 2.
    innovation_gate: float = 16.
    max_speed_mps: float = 50.
    max_predict_seconds: float = .60
    max_position_sigma_m: float = 3.
    stationary_window_seconds: float = .40
    stationary_radius_m: float = .15
    stationary_wake_distance_m: float = .30
    camera_switch_margin: float = .30

class BirdseyeBallTracker:
    def __init__(self,config=None):
        self.config=config or BirdseyeConfig()
        self.x=None;self.P=None;self.time=None;self.last_measurement_time=None
        self.source=None;self.history=deque();self.stationary=False;self.pending=None
        self.real_updates=0
        self.boundary_events=[]

    def _constrain_boundary(self,stage):
        if self.x is None:return
        before=self.x[:2].copy();limits=[self.config.field_length_m,self.config.field_width_m]
        for axis,limit in enumerate(limits):
            if 0<=self.x[axis]<=limit:continue
            side='min' if self.x[axis]<0 else 'max'
            self.x[axis]=float(np.clip(self.x[axis],0,limit))
            # No unobserved bounce: cancel only the outward normal velocity, keep tangential motion.
            if (side=='min' and self.x[axis+2]<0) or (side=='max' and self.x[axis+2]>0):self.x[axis+2]=0.
            goal=axis==0 and self.config.goal_mouth_y_min_m<=self.x[1]<=self.config.goal_mouth_y_max_m
            self.boundary_events.append(dict(stage=stage,axis=axis,side=side,reason='goal_mouth_depth_unknown' if goal else 'field_boundary_limited',unconstrained_xy_m=before.tolist()))
            # Do not pretend the clipped state is an additional precise observation.
            self.P[axis,axis]+=.01

    def _R(self,o):
        # Confidence is a heuristic weight, not a calibrated measurement probability.
        sigma=self.config.measurement_sigma_m*(1+1.5*(1-float(o['confidence'])))
        return np.eye(2)*sigma*sigma

    def _predict(self,dt):
        F=np.eye(4);F[0,2]=F[1,3]=dt
        G=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
        accel=self.config.stationary_acceleration_sigma_mps2 if self.stationary else self.config.acceleration_sigma_mps2
        if not self.stationary:accel=max(accel,min(self.config.moving_acceleration_sigma_mps2,12+np.linalg.norm(self.x[2:])*2))
        self.x=F@self.x;self.P=F@self.P@F.T+G@G.T*accel**2
        if self.stationary:self.x[2:]*=math.exp(-dt/.10)

    def _distance(self,o):
        delta=np.asarray(o['xy_m'],float)-self.x[:2]
        S=self.P[:2,:2]+self._R(o)
        return float(delta@np.linalg.solve(S,delta))

    def _initialize(self,o,t):
        self.x=np.r_[np.asarray(o['xy_m'],float),0.,0.]
        self.P=np.diag([.5,.5,100.,100.]);self.source=o['camera_id']
        self.last_measurement_time=t;self.stationary=False;self.history.clear()

    def _correct(self,o,t):
        z=np.asarray(o['xy_m'],float);R=self._R(o);H=np.array([[1.,0,0,0],[0,1.,0,0]])
        residual=z-H@self.x
        if self.stationary and np.linalg.norm(residual)>self.config.stationary_wake_distance_m:
            self.stationary=False;self.P[2:,2:]+=np.eye(2)*25;self.P[:2,:2]+=np.eye(2)*.25
        K=np.linalg.solve(H@self.P@H.T+R,H@self.P).T
        self.x+=K@residual
        I=np.eye(4)-K@H;self.P=I@self.P@I.T+K@R@K.T
        self.P=(self.P+self.P.T)/2
        self.last_measurement_time=t;self.real_updates+=1
        cam=o['camera_id']
        if cam!=self.source:self.history.clear()
        self.source=cam
        self.history.append((t,z.copy()))
        while self.history and t-self.history[0][0]>self.config.stationary_window_seconds+.05:self.history.popleft()
        if len(self.history)>=5 and t-self.history[0][0]>=self.config.stationary_window_seconds*.8:
            positions=np.array([p for _,p in self.history]);center=np.median(positions,axis=0)
            stopped=np.max(np.linalg.norm(positions-center,axis=1))<=self.config.stationary_radius_m
            self.stationary=bool(stopped)
            if self.stationary:self.x[2:]*=.15

    def step(self,t,observations):
        t=float(t)
        if self.time is not None and t<=self.time:raise ValueError('Timestamps must strictly increase')
        self.boundary_events=[]
        valid=[];rejected=[]
        for o in observations:
            xy=np.asarray(o.get('xy_m',[]),float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or not np.isfinite(o.get('confidence',float('nan'))) or float(o['confidence'])<self.config.min_confidence:
                rejected.append(dict(camera_id=o.get('camera_id'),reason='invalid_or_low_confidence'));continue
            bounded=np.clip(xy,[0,0],[self.config.field_length_m,self.config.field_width_m])
            distance=float(np.linalg.norm(xy-bounded))
            if distance>self.config.max_observation_boundary_error_m:
                rejected.append(dict(camera_id=o['camera_id'],reason='projection_outside_field',outside_distance_m=distance,raw_xy_m=xy.tolist()));continue
            obs=dict(o)
            if distance>0:
                obs['raw_xy_m']=xy.tolist();obs['xy_m']=bounded.tolist();obs['boundary_adjustment_m']=distance
                self.boundary_events.append(dict(stage='measurement',camera_id=o['camera_id'],reason='near_boundary_projection_limited',raw_xy_m=xy.tolist(),adjusted_xy_m=bounded.tolist()))
            valid.append(obs)
        if len({o['camera_id'] for o in valid})!=len(valid):raise ValueError('At most one real observation per camera')
        previous_source=self.source
        if self.x is not None:
            self._predict(t-self.time)
            self._constrain_boundary('prediction')
        self.time=t;selected=None;status='missing';reinitialized=False;pair_distance=None
        step_dt=0. if self.last_measurement_time is None else t-self.last_measurement_time
        track_lost=self.x is not None and step_dt>self.config.max_predict_seconds
        gated=[]
        for o in valid:
            if self.x is None or (not track_lost and self._distance(o)<=self.config.innovation_gate):gated.append(o)
            else:rejected.append(dict(camera_id=o['camera_id'],reason='lost_requires_confirmation' if track_lost else 'motion_gate',innovation=self._distance(o)))
        # Do not sequentially double-count cameras. Agreeing observations become one conservative measurement.
        if len(gated)==2:
            pair_distance=float(np.linalg.norm(np.asarray(gated[0]['xy_m'])-gated[1]['xy_m']))
            if pair_distance<=self.config.agreement_m:
                weights=np.array([1/self._R(o)[0,0] for o in gated]);weights/=weights.sum()
                xy=sum(w*np.asarray(o['xy_m']) for w,o in zip(weights,gated))
                selected=dict(xy_m=xy.tolist(),confidence=min(o['confidence'] for o in gated),camera_id='both')
                status='observed_both'
        if selected is None and gated:
            def cost(o):
                continuity=0 if self.x is None else self._distance(o)
                return continuity-.5*float(o['confidence'])-(self.config.camera_switch_margin if o['camera_id']==self.source else 0)
            selected=min(gated,key=cost);status='observed_single' if len(valid)==1 else 'observed_selected'
        # After a gated-out maneuver or a lost track, require two coherent real observations before reacquiring.
        if selected is None and valid:
            best=max(valid,key=lambda o:o['confidence'])
            if self.pending is not None:
                last_t,last_o=self.pending;dt=t-last_t;dist=np.linalg.norm(np.asarray(best['xy_m'])-np.asarray(last_o['xy_m']))
                if 0<dt<=.15 and best['camera_id']==last_o['camera_id'] and dist<=self.config.max_speed_mps*dt+.15:
                    old_gap=t-self.last_measurement_time if self.last_measurement_time is not None else float('inf')
                    # Nearby coherent maneuvers may reset; distant jumps need the old track to be genuinely lost.
                    reachable=self.x is None or np.linalg.norm(np.asarray(best['xy_m'])-self.x[:2])<=.5+self.config.max_speed_mps*dt
                    if reachable or old_gap>self.config.max_predict_seconds:
                        velocity=(np.asarray(best['xy_m'])-np.asarray(last_o['xy_m']))/dt
                        self._initialize(best,t);self.x[2:]=velocity;selected=best;status='reacquired';reinitialized=True
            self.pending=(t,best)
        elif selected is not None:self.pending=None
        if selected is not None:
            if self.x is None:self._initialize(selected,t);status='initialized'
            self._correct(selected,t)
            self._constrain_boundary('correction')
        gap=None if self.last_measurement_time is None else t-self.last_measurement_time
        sigma=None if self.P is None else float(np.sqrt(max(np.linalg.eigvalsh(self.P[:2,:2]))))
        visible=self.x is not None and gap<=self.config.max_predict_seconds and sigma<=self.config.max_position_sigma_m
        if selected is None:status='predicted' if visible else 'missing'
        return dict(boundary_events=list(self.boundary_events),boundary_limited=bool(self.boundary_events),timestamp_s=t,status=status,xy_m=self.x[:2].tolist() if visible else None,velocity_mps=self.x[2:].tolist() if visible else None,speed_mps=float(np.linalg.norm(self.x[2:])) if visible else None,position_sigma_m=sigma,mode='stationary' if self.stationary else 'moving',source_camera=selected['camera_id'] if selected is not None else None,last_source_camera=self.source,gap_since_real_observation_s=gap,real_observation=selected is not None,available_cameras=[o['camera_id'] for o in valid],rejected=rejected,pair_disagreement_m=pair_distance,source_changed=selected is not None and previous_source is not None and selected['camera_id']!=previous_source,reinitialized=reinitialized)
