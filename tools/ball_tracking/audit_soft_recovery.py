"""Matched-frame audit of cached hard/soft/refit outputs; no inference."""
import json,os,sys,hashlib
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.ball_segment_recovery import refit_segment,seed_from_failed_trace
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
geo=CameraGeometry.load()
def project(cam,p):
    x=np.asarray(p,float).copy();x[2]/=geo.z_height_sign;m=geo.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3]
    if (R@x+t)[2]<=.01:return np.full(2,np.nan)
    return cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(R)[0],t,m.K,m.dist)[0].reshape(2)
def load(path):return [json.loads(l) for l in path.read_text().splitlines()]
source=load(ROOT/'outputs/evaluation/player_contact_scene1492_inputs_v1/frames.jsonl')
paths=dict(old='imm_player_contact_scene1492_v2',soft='imm_soft_scene1492_v1',refit='imm_soft_recovery_scene1492_v3')
runs={k:load(ROOT/'outputs/evaluation'/v/'frames.jsonl') for k,v in paths.items()}
def state(r):return np.array(r['offline']['smoothed_x']) if r.get('offline') else np.array(r['xyz_m']) if r.get('xyz_m') is not None else None
def stats(values):return dict(count=len(values),mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95))) if values else dict(count=0)
report={'warning':'Same measurement fit, NOT independent 3D accuracy; calibration and synchronization unverified','windows':{}}
for name,lo,hi in [('all',0,len(source)),('turn1506',368,387),('shot1508',416,445),('pre_shot_control',389,416),('late_control',760,790)]:
    common=[i for i in range(lo,hi) if all(state(run[i]) is not None for run in runs.values())]
    output={}
    for key,run in runs.items():
        errors=[];steps=[];speeds=[];z=[]
        for i in common:
            x=state(run[i]);z.append(float(x[2]))
            if len(x)>3:speeds.append(float(np.linalg.norm(x[3:])))
            for o in source[i]['observations']:
                uv=project(o['camera_id'],x[:3])
                if np.isfinite(uv).all():errors.append(float(np.linalg.norm(uv-o['pixel_xy'])))
            if i>lo and state(run[i-1]) is not None:steps.append(float(np.linalg.norm(x[:3]-state(run[i-1])[:3])))
        output[key]=dict(matched_frames=len(common),pixels=stats(errors),position_step_m=stats(steps),speed_mps=stats(speeds),
                         z_min=min(z) if z else None,z_max=max(z) if z else None,
                         available_frames=sum(state(run[i]) is not None for i in range(lo,hi)),offline_frames=sum(bool(run[i].get('offline')) for i in range(lo,hi)))
    report['windows'][name]=output
report['episodes']={}
for key,path in paths.items():
    summary=json.loads((ROOT/'outputs/evaluation'/path/'summary.json').read_text())
    report['episodes'][key]=dict(complete=sum(e['status']=='complete' for e in summary['episodes']),total=len(summary['episodes']),recovery_accepted=summary.get('recovery_accepted',0))
# Explicitly reopen the previously failed real segment, preserving its prefix.
base=ROOT/'outputs/evaluation/imm_player_contact_scene1492_v2'
oldtrace=json.loads((base/'failed_000416_000437.json').read_text())
frames=[dict(timestamp_s=r['timestamp_s'],observations=r['observations']) for r in source[416:445]]
events=json.loads((base/'player_contacts.json').read_text())['events']
for event in events:
    i=event['transition_index']-416
    if 0<i<len(frames):frames[i]['contact_event']=event
x=np.array(oldtrace['nodes'][0]['x']);P=np.array(oldtrace['nodes'][0]['P'])
hard=OfflineBallIMM(project,OfflineConfig(soft_physics=False));failed=False
try:hard.run(frames,x,P,'ground')
except ValueError:failed=True
if failed:
    seed=seed_from_failed_trace(hard,frames)
    repaired,audit=refit_segment(OfflineBallIMM(project),frames,x,P,seed['frames'])
    report['reopen_old_failure']=audit
    if repaired:
        (ROOT/'outputs/evaluation/imm_soft_recovery_scene1492_v3/reopened_1508.json').write_text(json.dumps(dict(frames=repaired,audit=audit),default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
else:report['reopen_old_failure']={'reason':'hard replay did not reproduce failure'}
report['code_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SRC/'soccer_analyzer/tracking/ball_imm_offline.py',SRC/'soccer_analyzer/tracking/ball_segment_recovery.py',ROOT/'tools/ball_tracking/replay_imm_offline.py']}
out=ROOT/'outputs/evaluation/imm_soft_recovery_scene1492_v3/comparison.json'
out.write_text(json.dumps(report,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))
for name,window in report['windows'].items():
    print(name,{key:dict(pixel_mean=round(v['pixels'].get('mean',0),2),count=v['pixels']['count'],available=v['available_frames']) for key,v in window.items()})
print('episodes',report['episodes']);print('reopened',report['reopen_old_failure'])
