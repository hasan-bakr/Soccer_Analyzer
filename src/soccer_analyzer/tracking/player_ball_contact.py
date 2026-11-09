"""Camera-local player evidence and offline contact change-point candidates.

No claim of ownership from bbox overlap. Missing ball frames do not erase the
short observation history. All thresholds are experimental and configurable.
"""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass(frozen=True)
class ContactConfig:
    window_s: float = .24
    max_gap_s: float = .16
    min_side_samples: int = 3
    min_turn_deg: float = 35.
    min_pixel_speed: float = 40.
    min_velocity_change_px_s: float = 120.
    max_fit_error_px: float = 18.
    max_piecewise_ratio: float = .65
    bbox_margin_height: float = .10
    debounce_s: float = .28


def nearby_players(frame,cam,pixel,config):
    candidates=[]
    for player in frame.get('players',[]):
        if player['camera_id']!=cam or not player.get('observed',True):continue
        b=np.array(player['bbox'],float);size=b[2:]-b[:2]
        if np.any(size<=0):continue
        offset=np.maximum(np.maximum(b[:2]-pixel,pixel-b[2:]),0)
        distance=float(np.linalg.norm(offset))
        if distance<=4+config.bbox_margin_height*size[1]:
            candidates.append(dict(camera_id=cam,track_id=player['track_id'],bbox=b.tolist(),
                bbox_distance_px=distance,relative_xy=((pixel-b[:2])/size).tolist(),
                evidence='bbox_proximity_only_not_possession'))
    return candidates


def annotate_contacts(frames,config=None):
    c=config or ContactConfig();times=np.array([f['timestamp_s'] for f in frames])
    if np.any(np.diff(times)<=0):raise ValueError('Increasing timestamps required')
    # Deliberately retain camera-local identities; do not invent cross-view IDs.
    cams=sorted({o['camera_id'] for f in frames for o in f['observations']})
    tracks={cam:[(i,np.array(o['pixel_xy'],float)) for i,f in enumerate(frames) for o in f['observations'] if o['camera_id']==cam] for cam in cams}
    relationships=[]
    for f in frames:
        near=[]
        for o in f['observations']:near+=nearby_players(f,o['camera_id'],np.array(o['pixel_xy']),c)
        relationships.append(dict(timestamp_s=f['timestamp_s'],candidates=near,owner=None,
                                  status='proximity_only' if near else 'unknown'))
    raw=[]
    for k in range(1,len(frames)-1):
        evidence=[]
        for cam,samples in tracks.items():
            window=[(j,p) for j,p in samples if abs(times[j]-times[k])<=c.window_s]
            before=[z for z in window if z[0]<=k];after=[z for z in window if z[0]>k]
            if min(len(before),len(after))<c.min_side_samples:continue
            if times[after[0][0]]-times[before[-1][0]]>c.max_gap_s:continue
            ids=np.array([j for j,p in window]);y=np.array([p for j,p in window]);dt=times[ids]-times[k]
            A=np.c_[np.ones(len(dt)),np.minimum(dt,0),np.maximum(dt,0)]
            coef=np.linalg.lstsq(A,y,rcond=None)[0];fit=A@coef
            error=float(np.sqrt(np.mean(np.sum((fit-y)**2,axis=1))))
            B=np.c_[np.ones(len(dt)),dt];single=B@np.linalg.lstsq(B,y,rcond=None)[0]
            original=float(np.sqrt(np.mean(np.sum((single-y)**2,axis=1))))
            v0,v1=coef[1:];s0=np.linalg.norm(v0);s1=np.linalg.norm(v1)
            angle=float(np.degrees(np.arccos(np.clip(v0@v1/max(s0*s1,1e-9),-1,1))))
            if min(s0,s1)<c.min_pixel_speed or angle<c.min_turn_deg:continue
            if np.linalg.norm(v1-v0)<c.min_velocity_change_px_s:continue
            if error>c.max_fit_error_px or error/max(original,1e-9)>c.max_piecewise_ratio:continue
            # Short bbox gap allowed, but only actual player detections qualify.
            near=[]
            for j in range(max(0,k-2),min(len(frames),k+3)):
                if abs(times[j]-times[k])<=.085:
                    near+=nearby_players(frames[j],cam,coef[0],c)
            byid={n['track_id']:n for n in near}
            if not byid:continue
            evidence.append(dict(camera_id=cam,turn_deg=angle,fit_error_px=error,
                single_fit_error_px=original,velocity_before_px_s=v0.tolist(),velocity_after_px_s=v1.tolist(),
                contact_pixel=coef[0].tolist(),player_candidates=list(byid.values()),
                observation_indices=ids.tolist(),max_observed_gap_s=float(np.max(np.diff(times[ids])))))
        if evidence:
            quality=float(np.mean([e['fit_error_px']/max(e['single_fit_error_px'],1e-9) for e in evidence]))
            raw.append(dict(anchor_index=k,transition_index=k+1,timestamp_s=float(times[k]),
                evidence=evidence,quality=quality,confirmed_contact=False,offline=True))
    # NMS in time; prefer a clean change point, not an arbitrary score threshold.
    selected=[]
    for event in sorted(raw,key=lambda e:e['quality']):
        if all(abs(event['timestamp_s']-x['timestamp_s'])>c.debounce_s for x in selected):selected.append(event)
    selected.sort(key=lambda e:e['timestamp_s'])
    for idx,event in enumerate(selected):event['event_id']=f'contact-{idx:04d}'
    return dict(config=asdict(c),events=selected,relationships=relationships,
                semantics='candidate contact, not verified touch or ownership')
