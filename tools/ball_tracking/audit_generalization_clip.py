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

import argparse,copy
from soccer_analyzer.tracking.ball_measurement_selection import trajectory_quality,observation_id
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--before',type=Path,required=True);p.add_argument('--after',type=Path,required=True);p.add_argument('--skip-contacts',action='store_true')
a=p.parse_args();source=load(a.source);old=load(a.before/'frames.jsonl');new=load(a.after/'frames.jsonl')
assert len(source)==len(old)==len(new)
def state(r):
 if r.get('offline'):return np.array(r['offline']['smoothed_x'])
 if r.get('xyz_m') is not None:return np.r_[r['xyz_m'],r.get('velocity_mps') or [0,0,0]]
 return None
def stats(v):
 v=[float(x) for x in v if np.isfinite(x)]
 return dict(count=len(v),mean=float(np.mean(v)),median=float(np.median(v)),p95=float(np.percentile(v,95)),max=float(np.max(v))) if v else dict(count=0)
common=[i for i in range(len(source)) if state(old[i]) is not None and state(new[i]) is not None]
report=dict(warning='Same match, unseen time segment. Reprojection is not independent accuracy; discarded detections are not verified false positives.',frames=len(source),common_frames=len(common),start=source[0]['timestamp_s'],end=source[-1]['timestamp_s'],observation_counts=dict(Counter(len(r['observations']) for r in source)),runs={})
for key,rows,folder in [('before',old,a.before),('after',new,a.after)]:
 raw=[];selected=[];speeds=[];steps=[];excluded=[];flags=Counter();flagged=[];errors=[]
 for i in common:
  r=rows[i];x=state(r);off=r.get('offline',{});ex=off.get('excluded_observation_ids',[]);local=[]
  speeds.append(np.linalg.norm(x[3:]))
  if i>0 and state(rows[i-1]) is not None:steps.append(np.linalg.norm(x[:3]-state(rows[i-1])[:3]))
  for obs in source[i]['observations']:
   uv=project(obs['camera_id'],x[:3]);err=float(np.linalg.norm(uv-obs['pixel_xy'])) if np.isfinite(uv).all() else 1e6
   raw.append(err);local.append(err)
   if observation_id(source[i],obs) in ex:excluded.append(dict(index=i,timestamp_s=r['timestamp_s'],**obs,error_px=err))
   else:selected.append(err)
  errors.append(dict(index=i,timestamp_s=r['timestamp_s'],mean_px=float(np.mean(local)) if local else None,excluded=len(ex)))
 # Apply the SAME diagnostic to both existing offline paths, without altering them.
 for ep in json.loads((folder/'summary.json').read_text())['episodes']:
  lo,hi=ep['start'],ep['end'];rr=rows[lo:hi+1]
  if not all(r.get('offline') for r in rr):continue
  checked=trajectory_quality(project,source[lo:hi+1],copy.deepcopy([r['offline'] for r in rr]),12.)
  for i,r in enumerate(checked,lo):
   if r.get('acceptance_flags'):flagged.append(dict(index=i,timestamp_s=source[i]['timestamp_s'],flags=r['acceptance_flags']));flags.update(r['acceptance_flags'])
 common_excluded_count=len(excluded)
 excluded=[]
 for i,r in enumerate(rows):
  ex=r.get('offline',{}).get('excluded_observation_ids',[])
  for obs in source[i]['observations']:
   if observation_id(source[i],obs) in ex:
    x=state(r);uv=project(obs['camera_id'],x[:3]);err=float(np.linalg.norm(uv-obs['pixel_xy'])) if np.isfinite(uv).all() else 1e6
    excluded.append(dict(index=i,timestamp_s=r['timestamp_s'],**obs,error_px=err))
 report['runs'][key]=dict(raw_pixels=stats(raw),selected_pixels=stats(selected),excluded_count=len(excluded),common_excluded_count=common_excluded_count,excluded=excluded,no_final=sum(state(r) is None for r in rows),offline_frames=sum(bool(r.get('offline')) for r in rows),speed_mps=stats(speeds),step_m=stats(steps),flag_counts=dict(flags),flagged_frames=len(set(r['index'] for r in flagged)),flagged=flagged,per_frame=errors,summary=json.loads((folder/'summary.json').read_text()))
ref=json.loads((ROOT/'outputs/evaluation/imm_measurement_selection_scene1492_v3/summary.json').read_text())
report['same_tracking_config_as_scene1492']=ref['config']==report['runs']['after']['summary']['config']
refhash=json.loads((ROOT/'outputs/evaluation/imm_measurement_selection_scene1492_v3/comparison.json').read_text())['code_hashes']
report['code_hashes']={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in refhash}
report['same_tracking_code_as_scene1492']=report['code_hashes']==refhash
(a.after/'comparison.json').write_text(json.dumps(report,indent=2))
for key,r in report['runs'].items():print(key,{k:v for k,v in r.items() if k not in ['excluded','flagged','summary','per_frame']})
print('FROZEN',report['same_tracking_config_as_scene1492'],report['same_tracking_code_as_scene1492'])
if a.skip_contacts:raise SystemExit(0)
# Review all exclusions in context, grouped by frame/camera. No label mutation.
ex=report['runs']['after']['excluded'];caps={cam:cv2.VideoCapture('/home/hasan/Downloads/full_match_'+cam+'.mp4') for cam in ['cam1','cam2']}
for page in range((len(ex)+11)//12):
 sheet=np.zeros((3*250,4*400,3),np.uint8)
 for slot,o in enumerate(ex[page*12:(page+1)*12]):
  cap=caps[o['camera_id']];cap.set(cv2.CAP_PROP_POS_MSEC,o['timestamp_s']*1000);ok,im=cap.read();assert ok
  cx,cy=map(int,o['pixel_xy']);h,w=im.shape[:2];left=max(0,min(w-800,cx-400));top=max(0,min(h-440,cy-220))
  crop=im[top:top+440,left:left+800].copy();cv2.drawMarker(crop,(cx-left,cy-top),(0,0,255),cv2.MARKER_TILTED_CROSS,24,3)
  final=project(o['camera_id'],state(new[o['index']])[:3]);q=tuple(np.rint(final-[left,top]).astype(int))
  if 0<=q[0]<800 and 0<=q[1]<440:cv2.circle(crop,q,16,(0,255,0),3)
  tile=np.zeros((250,400,3),np.uint8);tile[30:]=cv2.resize(crop,(400,220))
  cv2.putText(tile,f"{o['index']} {o['timestamp_s']:.3f}s {o['camera_id']} {o['confidence']:.2f}",(5,20),0,.45,(255,255,255),1)
  rr,cc=divmod(slot,4);sheet[rr*250:(rr+1)*250,cc*400:(cc+1)*400]=tile
 cv2.imwrite(str(a.after/f'excluded_contact_{page+1:03d}.jpg'),sheet)
for cap in caps.values():cap.release()
