"""Fresh fixed-parameter dual-camera cache for an unseen temporal clip."""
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


import argparse,hashlib
from types import SimpleNamespace
from soccer_analyzer.perception.player_tracks import PlayerTracks
p=argparse.ArgumentParser()
p.add_argument('--start',type=float,required=True)
p.add_argument('--duration',type=float,default=35)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
model_path=ROOT/'assets/models/assemble/yolo26s_standard_ball_player_final9465_3072_clspw05_v1/best_ball_f1_epoch34_inference.pt'
cams=['cam1','cam2'];caps=[cv2.VideoCapture('/home/hasan/Downloads/full_match_'+c+'.mp4') for c in cams]
assert all(c.isOpened() for c in caps)
rates=[c.get(cv2.CAP_PROP_FPS) for c in caps];fps=rates[0]
first=int(np.ceil(a.start*fps));count=int(round(a.duration*fps))
positions=[]
for cap,rate in zip(caps,rates):
 pos=round(first/fps*rate);cap.set(cv2.CAP_PROP_POS_FRAMES,pos);positions.append(pos)
config=dict(start=first/fps,frames=count,fps=fps,rates=rates,imgsz=3072,ball_conf=.5,player_conf=.25,quantize=16,player_activation=.4,model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),calibration_verified=False,synchronization_verified=False,selection=f'{a.start:g}s selected before tracking; no clip-specific tuning')
cp=a.output/'config.json'
if cp.exists():assert json.loads(cp.read_text())==config
else:cp.write_text(json.dumps(config,indent=2))
cache_path=a.output/'detections.jsonl'
cache=[json.loads(l) for l in cache_path.read_text().splitlines()] if cache_path.exists() else []
trackers={c:PlayerTracks(frame_rate=25,activation=.4) for c in cams}
model=None;tracker=Ball3DUKF(project,BallUKFConfig(min_confidence=.5));rows=[];started=time.monotonic()
with cache_path.open('a') as log:
 for i in range(count):
  t=(first+i)/fps
  if i<len(cache):
   item=cache[i];assert abs(item['time']-t)<1e-8
   balls,people=item['balls'],item['players']
  else:
   if model is None:
    assert torch.cuda.is_available();torch.set_num_threads(2)
    model=YOLO(str(model_path));assert model.names[0]=='ball' and model.names[1]=='player'
   balls=[];people=[]
   for j,(cap,rate) in enumerate(zip(caps,rates)):
    target=round(t*rate)
    if positions[j]!=target:cap.set(cv2.CAP_PROP_POS_FRAMES,target);positions[j]=target
    ok,im=cap.read();positions[j]+=1;assert ok,(i,j)
    # Keep the previous run's separate class-specific inference calls.
    for cls,conf,dest in [(0,.5,balls),(1,.25,people)]:
     pred=model.predict(im,imgsz=3072,rect=True,device=0,quantize=16,conf=conf,classes=[cls],max_det=100,verbose=False)[0]
     dest.append([dict(box=b.tolist(),score=float(s)) for b,s in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.conf.cpu().numpy())])
   log.write(json.dumps(dict(time=t,balls=balls,players=people))+'\n');log.flush()
  obs=[];players=[]
  for cam,bb,dd in zip(cams,balls,people):
   if bb:
    d=max(bb,key=lambda d:d['score']);b=d['box'];obs.append(dict(camera_id=cam,pixel_xy=[(b[0]+b[2])/2,(b[1]+b[3])/2],confidence=d['score']))
   players.extend(trackers[cam].update(dd,cam))
  ss=seed(obs);r=tracker.step(t,obs,ss);r.update(observations=obs,stereo_seed=ss,players=players);rows.append(r)
  if i%50==0:print('INPUT',i,'/',count,'elapsed_s',round(time.monotonic()-started,1),'observations',len(obs),flush=True)
for cap in caps:cap.release()
(a.output/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
(a.output/'summary.json').write_text(json.dumps(dict(config,observation_counts=dict(Counter(len(r['observations']) for r in rows)),elapsed_s=time.monotonic()-started),indent=2))
print('DONE',a.output,flush=True)
