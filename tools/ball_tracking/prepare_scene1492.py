from pathlib import Path
import sys,os,json,time,subprocess
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(ROOT/'tools/temporal_yolo26_colab/deps'),str(SRC)]
import cv2,numpy as np,torch
from scipy.optimize import least_squares
from ultralytics import YOLO
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF,BallUKFConfig
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
geo=CameraGeometry.load()
def project(cam,p):
 x=np.array(p,float).copy();x[2]/=geo.z_height_sign;m=geo.models[cam];R=m.world_to_cam[:3,:3];T=m.world_to_cam[:3,3]
 if (R@x+T)[2]<=.01:return np.array([np.nan,np.nan])
 return cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(R)[0],T,m.K,m.dist)[0].reshape(2)
def seed(obs):
 if len(obs)!=2:return None
 coords=[]
 for o in obs:
  m=geo.models[o['camera_id']];coords.append(cv2.undistortPointsIter(np.array(o['pixel_xy'],float).reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(2,1))
 h=cv2.triangulatePoints(geo.models['cam1'].projection_norm,geo.models['cam2'].projection_norm,*coords).ravel()
 if not np.isfinite(h).all() or abs(h[3])<1e-9:return None
 x=h[:3]/h[3];x[2]*=geo.z_height_sign
 def residual(p):return np.concatenate([project(o['camera_id'],p)-o['pixel_xy'] for o in obs])
 if not np.isfinite(residual(x)).all():return None
 fit=least_squares(residual,x,max_nfev=100)
 if fit.success and np.isfinite(fit.fun).all():x=fit.x
 else:return None
 if max(np.linalg.norm(v) for v in residual(x).reshape(2,2))>100 or x[2]>7.5:return None
 if geo.epipolar_distance(tuple(obs[0]['pixel_xy']),tuple(obs[1]['pixel_xy']))>geo.geometry_cfg.epipolar_distance_px:return None
 x[2]=max(0,x[2]);return x.tolist()

base=ROOT/'outputs/video/standard_small_scene1492_th050';base.mkdir(parents=True,exist_ok=True)
oldbase=ROOT/'outputs/video/standard_small_epoch34_middle30s_ukf_th050'
old=[json.loads(l) for l in (oldbase/'detections.jsonl').read_text().splitlines()]
fps=1/(old[1]['time']-old[0]['time']);first=int(np.ceil(1492.01*fps));count=len(old)
cache={round(r['time']*fps):r['detections'] for r in old}
local=base/'detections.jsonl'
if local.exists():cache.update({round(r['time']*fps):r['detections'] for r in [json.loads(l) for l in local.read_text().splitlines()]})
caps=[cv2.VideoCapture('/home/hasan/Downloads/full_match_'+c+'.mp4') for c in ['cam1','cam2']]
rates=[c.get(cv2.CAP_PROP_FPS) for c in caps];positions=[]
for cap,rate in zip(caps,rates):
 pos=round(first/fps*rate);cap.set(cv2.CAP_PROP_POS_FRAMES,pos);positions.append(pos)
model=None;tracker=Ball3DUKF(project,BallUKFConfig(min_confidence=.5));rows=[];new=0
with local.open('a') as log:
 for i in range(count):
  frame_id=first+i;t=frame_id/fps;images=[]
  for j,(cap,rate) in enumerate(zip(caps,rates)):
   target=round(t*rate)
   while positions[j]<target:assert cap.grab();positions[j]+=1
   ok,im=cap.read();positions[j]+=1;assert ok;images.append(im)
  if frame_id in cache:dets=cache[frame_id]
  else:
   if model is None:
    assert torch.cuda.is_available()
    model=YOLO(str(ROOT/'assets/models/assemble/yolo26s_standard_ball_player_final9465_3072_clspw05_v1/best_ball_f1_epoch34_inference.pt'))
   dets=[]
   for im in images:
    r=model.predict(im,imgsz=3072,rect=True,device=0,quantize=16,conf=.5,classes=[0],max_det=100,verbose=False)[0]
    dets.append([dict(box=b.tolist(),score=float(v),cls=int(c)) for b,v,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy(),r.boxes.cls.cpu().numpy())])
   log.write(json.dumps(dict(time=t,detections=dets))+'\n');log.flush();new+=1
  obs=[]
  for cam,dd in zip(['cam1','cam2'],dets):
   balls=sorted([d for d in dd if d['cls']==0 and d['score']>=.5],key=lambda d:-d['score'])
   if balls:
    d=balls[0];b=d['box'];obs.append(dict(camera_id=cam,pixel_xy=[(b[0]+b[2])/2,(b[1]+b[3])/2],confidence=d['score']))
  ss=seed(obs);r=tracker.step(t,obs,ss);r.update(observations=obs,stereo_seed=ss);rows.append(r)
  if i%50==0:print(i,'/',count,'new inference pairs',new,flush=True)
for cap in caps:cap.release()
(base/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
(base/'info.json').write_text(json.dumps(dict(requested_start=1492.01,actual_start=first/fps,end=rows[-1]['timestamp_s'],fps=fps,frames=count,new_inference_pairs=new,filter_reset_at_start=True),indent=2))
print('DONE',base,flush=True)
