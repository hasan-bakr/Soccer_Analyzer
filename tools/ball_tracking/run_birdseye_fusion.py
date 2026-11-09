"""Replay cached detections through shared2D Kalman and compare on bird's-eye court."""
import sys,json,math,csv,hashlib,argparse
from pathlib import Path
from dataclasses import asdict
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
import cv2,numpy as np
from soccer_analyzer.tracking.ball_2d_kalman import BirdseyeConfig,BirdseyeBallTracker
parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'outputs/integration/fusion_01_120s_140s');parser.add_argument('--name',default='birdseye_kalman_v1');args=parser.parse_args()
BASE=args.input;OUT=BASE/args.name;OUT.mkdir(exist_ok=True)
def load(name):return [json.loads(x) for x in (BASE/name).read_text().splitlines()]
a=load('cam1/raw.jsonl');b=load('cam2/raw.jsonl');old={r['frame_idx']:r for r in load('fused.jsonl')};assert len(a)==len(b)
base=json.loads((BASE/'config.json').read_text());length,width=base['field_dimensions_assumed_m'];tracker=BirdseyeBallTracker();counts=Counter();rows=[];max_gap_run=0;gap_run=0;old_gap_run=0;max_old_gap_run=0
writer=cv2.VideoWriter(str(OUT/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1080));assert writer.isOpened()
GREEN=(0,255,0);YELLOW=(0,220,255);BLUE=(255,180,40);ORANGE=(0,150,255);WHITE=(240,240,240)
def point(xy):return (int(40+xy[0]/length*880),int(610+xy[1]/width*430))
def dot(im,xy,col,label,filled=False):
 if xy is None:return
 x,y=point(xy)
 if not(20<=x<=940 and 590<=y<=1060):return
 cv2.circle(im,(x,y),8,col,-1 if filled else 2);cv2.putText(im,label,(x+10,y),0,.5,col,1,cv2.LINE_AA)
def world(field):return [(field[0]-40)/1760*length,(field[1]-40)/932*width] if field is not None else None
for r1,r2 in zip(a,b):
 assert r1['frame_idx']==r2['frame_idx'];frame=r1['frame_idx'];observations=[]
 for cam,r in [('cam1',r1),('cam2',r2)]:
  obs=r.get('ball_detection')
  if obs:observations.append(dict(camera_id=cam,xy_m=obs['world_xy'],confidence=obs['confidence']))
 result=tracker.step(r1['source_seconds'],observations);previous=old.get(frame,{})
 result.update(frame_idx=frame,observations=observations,old_xy_m=world(previous.get('field_xy')),old_observation_type=previous.get('selected_observation_type'),old_trusted=previous.get('trusted_for_tracking'))
 rows.append(result);counts['frames']+=1;counts[result['status']]+=1;counts['position_frames']+=result['xy_m'] is not None;counts['real_update_frames']+=result['real_observation'];counts['old_position_frames']+=previous.get('field_xy') is not None;counts['stationary_mode_frames']+=result['mode']=='stationary';counts['reacquisitions']+=result['reinitialized'];counts['source_state_changes']+=result['source_changed']
 counts['raw_union_frames']+=bool(observations)
 counts['boundary_limited_frames']+=result['boundary_limited']
 counts['outside_observations_rejected']+=sum(o['reason']=='projection_outside_field' for o in result['rejected'])
 if r1['ball_detection'] is None and r2['ball_detection'] is not None:
  counts['cam1_missing_cam2_detected']+=1;counts['cam2_real_update_during_cam1_gap']+=result['real_observation'] and result['source_camera']=='cam2'
 if r2['ball_detection'] is None and r1['ball_detection'] is not None:
  counts['cam2_missing_cam1_detected']+=1;counts['cam1_real_update_during_cam2_gap']+=result['real_observation'] and result['source_camera']=='cam1'
 gap_run=gap_run+1 if result['xy_m'] is None else 0;max_gap_run=max(max_gap_run,gap_run)
 old_gap_run=old_gap_run+1 if previous.get('field_xy') is None else 0;max_old_gap_run=max(max_old_gap_run,old_gap_run)
 im=np.zeros((1080,1920,3),np.uint8)
 for k,cam in enumerate(['cam1','cam2']):
  thumb=cv2.imread(str(BASE/cam/f'{frame:06d}.jpg'));assert thumb is not None;im[:540,k*960:(k+1)*960]=thumb
 cv2.putText(im,'SHARED2D TRACK | Green=real update Yellow=prediction White=previous fusion',(25,575),0,.65,WHITE,1,cv2.LINE_AA)
 cv2.rectangle(im,(40,610),(920,1040),(140,140,140),2);cv2.line(im,(480,610),(480,1040),(140,140,140),1)
 for gx in [40,920]:
  y1=point([0,tracker.config.goal_mouth_y_min_m])[1];y2=point([0,tracker.config.goal_mouth_y_max_m])[1]
  cv2.line(im,(gx,y1),(gx,y2),(0,0,0),4)
  cv2.circle(im,(gx,y1),4,ORANGE,-1);cv2.circle(im,(gx,y2),4,ORANGE,-1)
  cv2.putText(im,'goal',(gx-18,(y1+y2)//2),0,.4,ORANGE,1)

 for obs in observations:dot(im,obs['xy_m'],BLUE if obs['camera_id']=='cam1' else ORANGE,obs['camera_id'])
 dot(im,result['old_xy_m'],WHITE,'old')
 color=GREEN if result['real_observation'] else YELLOW
 dot(im,result['xy_m'],color,'KF2D'+(' LIMIT' if result['boundary_limited'] else ''),True)
 if result['xy_m'] is not None:
  pos=point(result['xy_m']);radius=max(1,round(result['position_sigma_m']/length*880));cv2.circle(im,pos,min(radius,90),color,1)
 texts=[f't={r1["source_seconds"]:.3f}s frame={frame}',f'status={result["status"]} source={result["source_camera"]}',f'mode={result["mode"]} | actual observation={result["real_observation"]}',f'XY={result["xy_m"]}',f'speed={result["speed_mps"]:.2f}m/s' if result['speed_mps'] is not None else 'speed=N/A',f'gap since measurement={result["gap_since_real_observation_s"]:.2f}s' if result['gap_since_real_observation_s'] is not None else 'no initialization',f'position uncertainty={result["position_sigma_m"]:.2f}m' if result['position_sigma_m'] is not None else 'uncertainty=N/A',f'old={previous.get("selected_observation_type")}',f'rejected={len(result["rejected"])} boundaryLimited={result["boundary_limited"]}','Boundary: stop outward prediction, no guessed bounce','No stereo height; no permanent camera-offset learning','Geometry and synchronization still unverified']
 for j,line in enumerate(texts):cv2.putText(im,line,(965,610+j*36),0,.56,WHITE,1,cv2.LINE_AA)
 writer.write(im)
 if frame in [3200,3343,3350,3397] or frame-a[0]['frame_idx'] in [len(a)//4,len(a)//2,3*len(a)//4]:cv2.imwrite(str(OUT/f'preview_{frame}.jpg'),im)
writer.release()
assert all(r['xy_m'] is None or (0<=r['xy_m'][0]<=length and 0<=r['xy_m'][1]<=width) for r in rows)
with (OUT/'frames.jsonl').open('w') as f:
 for r in rows:f.write(json.dumps(r)+'\n')
with (OUT/'frame_metrics.csv').open('w',newline='') as f:
 fields=['frame_idx','timestamp_s','status','source_camera','real_observation','mode','speed_mps','position_sigma_m','gap_since_real_observation_s','xy_m','old_xy_m','old_trusted','boundary_limited'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
config=dict(tracker=asdict(tracker.config),source=str(BASE),input_hashes={n:hashlib.sha256((BASE/n).read_bytes()).hexdigest() for n in ['cam1/raw.jsonl','cam2/raw.jsonl','config.json']},coordinates='metres on assumed42x23.3 court; derived from existing homography, not measured3D',automatic_camera_alignment=False,production_fusion_replaced=False)
(OUT/'config.json').write_text(json.dumps(config,indent=2))
cap=cv2.VideoCapture(str(OUT/'comparison.mp4'));decoded=0
while cap.read()[0]:decoded+=1
cap.release();assert decoded==len(rows)
summary=dict(counts=counts,longest_position_gap_frames=max_gap_run,old_longest_position_gap_frames=max_old_gap_run,video_frames_verified=decoded,warning='Coverage is not accuracy. No metric GT, synchronization unverified, single-camera homography assumes ground plane. This replay uses raw D1 detections, not jersey/global-player context.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(OUT)
