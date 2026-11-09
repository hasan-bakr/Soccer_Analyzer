"""Compare fixed windows and disclose all discarded observations."""
import json,sys,os,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.ball_measurement_selection import annotate_measurements
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
geo=CameraGeometry.load()
def project(cam,p):
    x=np.array(p,float).copy();x[2]/=geo.z_height_sign;m=geo.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3]
    if (R@x+t)[2]<=.01:return np.full(2,np.nan)
    return cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(R)[0],t,m.K,m.dist)[0].reshape(2)
def load(p):return [json.loads(l) for l in p.read_text().splitlines()]
base=ROOT/'outputs/evaluation';out=base/'imm_measurement_selection_scene1492_v3'
old=load(base/'imm_soft_recovery_scene1492_v3/frames.jsonl');new=load(out/'frames.jsonl')
source=load(base/'player_contact_scene1492_inputs_v1/frames.jsonl')
def state(row):
    if row.get('offline'):return np.array(row['offline']['smoothed_x'])
    if row.get('xyz_m') is not None:return np.r_[row['xyz_m'],row.get('velocity_mps') or [0,0,0]]
    return None
def stats(v):return dict(count=len(v),mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(np.max(v))) if v else dict(count=0)
report=dict(warning='In-sample reprojection, not independent 3D accuracy. Other exclusions are NOT human-confirmed false positives.',windows={})
for name,lo,hi in [('all',0,876),('glove1497',127,151),('turn1506',368,387),('shot1508',416,445),('pre_shot_control',389,416),('late_control',760,790)]:
    common=[i for i in range(lo,hi) if state(old[i]) is not None and state(new[i]) is not None];entry={}
    for key,rows in [('before',old),('after',new)]:
        raw=[];known_valid=[];selected=[];steps=[];speeds=[];excluded=0
        for i in common:
            x=state(rows[i]);speeds.append(float(np.linalg.norm(x[3:])))
            ex=rows[i].get('offline',{}).get('excluded_observation_ids',[])
            for obs in new[i]['observations']:
                uv=project(obs['camera_id'],x[:3]);error=float(np.linalg.norm(uv-obs['pixel_xy'])) if np.isfinite(uv).all() else 1e6
                raw.append(error)
                if not (i==137 and obs['camera_id']=='cam2'):known_valid.append(error)
                if obs.get('observation_id') not in ex:selected.append(error)
                else:excluded+=1
            if i>lo and state(rows[i-1]) is not None:steps.append(float(np.linalg.norm(x[:3]-state(rows[i-1])[:3])))
        entry[key]=dict(common_frames=len(common),raw_pixels=stats(raw),pixels_except_confirmed_glove=stats(known_valid),selected_pixels=stats(selected),excluded=excluded,step_m=stats(steps),speed_mps=stats(speeds))
    report['windows'][name]=entry
excluded=[];flags=Counter()
for i,row in enumerate(new):
    off=row.get('offline',{});flags.update(off.get('acceptance_flags',[]))
    for obs in row['observations']:
        if obs.get('observation_id') in off.get('excluded_observation_ids',[]):
            excluded.append(dict(index=i,timestamp_s=row['timestamp_s'],camera_id=obs['camera_id'],confidence=obs.get('confidence'),observation_id=obs['observation_id'],pixel_xy=obs['pixel_xy']))
report.update(total_observations=sum(len(r['observations']) for r in new),excluded_observations=excluded,exclusion_count=len(excluded),flag_counts=dict(flags),
              flagged_frames=sum(bool(r.get('offline',{}).get('acceptance_flags')) for r in new),glove_epipolar=new[137]['epipolar'])
report['glove_event']={key:dict(speed_mps=float(np.linalg.norm(state(rows[137])[3:])),next_step_m=float(np.linalg.norm(state(rows[138])[:3]-state(rows[137])[:3])),
                               xyz=state(rows[137])[:3].tolist(),excluded=rows[137].get('offline',{}).get('excluded_observation_ids',[])) for key,rows in [('before',old),('after',new)]}
# Same local prior/data, beam-width sensitivity. No additional detector run.
frames=annotate_measurements([dict(timestamp_s=r['timestamp_s'],observations=r['observations']) for r in source],geo.models,{'cam1':(3840,2160),'cam2':(3840,2160)})
for event in json.loads((out/'player_contacts.json').read_text())['events']:frames[event['transition_index']]['contact_event']=event
sensitivity=[]
for lo,hi in [(127,189),(416,437)]:
    cached=json.loads((out/f'episode_{lo:06d}_{hi:06d}.json').read_text());anchor=cached['hypothesis_nodes'][0]
    e=OfflineBallIMM(project,OfflineConfig(measurement_selection=True,beam_width=12))
    r=e.run(frames[lo:hi+1],anchor['x'],anchor['P'],e.modes[anchor['mode']])
    index=137 if lo==127 else 420;a=r['frames'][index-lo];b=cached['frames'][index-lo]
    sensitivity.append(dict(start=lo,end=hi,index=index,beam12_used=a['used_observation_ids'],beam24_used=b['used_observation_ids'],
                            beam12_speed=float(np.linalg.norm(a['smoothed_x'][3:])),beam24_speed=float(np.linalg.norm(b['smoothed_x'][3:])),
                            position_difference_m=float(np.linalg.norm(np.array(a['smoothed_x'])[:3]-b['smoothed_x'][:3]))))
report['beam_width_sensitivity']=sensitivity
report['code_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [SRC/'soccer_analyzer/tracking/ball_measurement_selection.py',SRC/'soccer_analyzer/tracking/ball_imm_offline.py',SRC/'soccer_analyzer/tracking/ball_segment_recovery.py',ROOT/'tools/ball_tracking/replay_imm_offline.py']}
(out/'comparison.json').write_text(json.dumps(report,indent=2))
for name,w in report['windows'].items():print(name,{key:dict(raw=round(v['raw_pixels'].get('mean',0),2),except_glove=round(v['pixels_except_confirmed_glove'].get('mean',0),2),selected=round(v['selected_pixels'].get('mean',0),2),excluded=v['excluded']) for key,v in w.items()})
print('glove',report['glove_event']);print('excluded',len(excluded),'/',report['total_observations']);print('flags',dict(flags));print('beam',sensitivity)
