"""Cache player detections and camera-local ByteTrack IDs; preserve ball data."""
import os,sys,json,hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(ROOT/'tools/temporal_yolo26_colab/deps'),str(SRC)]
os.environ.setdefault('MPLBACKEND','Agg')
import cv2,torch
from ultralytics import YOLO
from soccer_analyzer.perception.player_tracks import PlayerTracks
BASE=ROOT/'outputs/video/standard_small_scene1492_th050'
OUT=ROOT/'outputs/evaluation/player_contact_scene1492_inputs_v1';OUT.mkdir(parents=True,exist_ok=True)
source=[json.loads(l) for l in (BASE/'frames.jsonl').read_text().splitlines()]
model_path=ROOT/'assets/models/assemble/yolo26s_standard_ball_player_final9465_3072_clspw05_v1/best_ball_f1_epoch34_inference.pt'
config=dict(model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256((BASE/'frames.jsonl').read_bytes()).hexdigest(),imgsz=3072,conf=.25,classes=[1],quantize=16,player_activation=.4)
cp=OUT/'config.json'
if cp.exists():assert json.loads(cp.read_text())==config,'Cache config mismatch'
else:cp.write_text(json.dumps(config,indent=2))
cache_path=OUT/'player_detections.jsonl'
cache=[json.loads(l) for l in cache_path.read_text().splitlines()] if cache_path.exists() else []
for i,r in enumerate(cache):assert r['timestamp_s']==source[i]['timestamp_s']
model=None
cams=['cam1','cam2'];caps=[cv2.VideoCapture('/home/hasan/Downloads/full_match_'+c+'.mp4') for c in cams]
rates=[c.get(cv2.CAP_PROP_FPS) for c in caps];positions=[]
for cap,rate in zip(caps,rates):
 p=round(source[0]['timestamp_s']*rate);cap.set(cv2.CAP_PROP_POS_FRAMES,p);positions.append(p)
trackers={c:PlayerTracks(frame_rate=25,activation=.4) for c in cams}
rows=[]
with cache_path.open('a') as log:
 for i,r in enumerate(source):
  if i<len(cache):dets=cache[i]['detections']
  else:
   if model is None:
    assert torch.cuda.is_available();model=YOLO(str(model_path));assert model.names[1]=='player'
   dets=[]
   for j,(cap,rate) in enumerate(zip(caps,rates)):
    target=round(r['timestamp_s']*rate)
    if positions[j]!=target:cap.set(cv2.CAP_PROP_POS_FRAMES,target);positions[j]=target
    ok,im=cap.read();positions[j]+=1;assert ok
    pred=model.predict(im,imgsz=3072,rect=True,device=0,quantize=16,conf=.25,classes=[1],max_det=100,verbose=False)[0]
    dets.append([dict(box=b.tolist(),score=float(s)) for b,s in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.conf.cpu().numpy())])
   log.write(json.dumps(dict(timestamp_s=r['timestamp_s'],detections=dets))+'\n');log.flush()
  players=[]
  for cam,dd in zip(cams,dets):
   players.extend(trackers[cam].update(dd,cam))
  rows.append(dict(r,players=players))
  if i%100==0:print('players',i,'/',len(source),'tracked',len(players),flush=True)
for cap in caps:cap.release()
(OUT/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
print('DONE',OUT,flush=True)
