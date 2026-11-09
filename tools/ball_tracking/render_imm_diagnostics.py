"""Render cached IMM paths and a failed episode, without detector inference."""
import sys,os,json,subprocess
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM
BASE=ROOT/'outputs/evaluation/imm_offline_small_middle30s_v2'
OUT=ROOT/'outputs/video/imm_offline_diagnostics_v1';OUT.mkdir(parents=True,exist_ok=True)
source=[json.loads(l) for l in (ROOT/'outputs/video/standard_small_epoch34_middle30s_ukf_th050/frames.jsonl').read_text().splitlines()]
merged=[json.loads(l) for l in (BASE/'frames.jsonl').read_text().splitlines()]
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
geo=CameraGeometry.load()
def project(cam,p):
    x=np.asarray(p,float).copy();x[2]/=geo.z_height_sign
    m=geo.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3]
    if (R@x+t)[2]<=.01:return np.full(2,np.nan)
    return cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(R)[0],t,m.K,m.dist)[0].reshape(2)
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
    return x
tracker=Ball3DUKF(project)
for r in source[:122]:tracker.step(r['timestamp_s'],r['observations'],r.get('stereo_seed'))
engine=OfflineBallIMM(project)
frames=[dict(timestamp_s=r['timestamp_s'],observations=r['observations']) for r in source[121:209]]
try:engine.run(frames,tracker.x,tracker.P,'air' if tracker.airborne else 'ground')
except ValueError as e: print('Expected failure:',e,flush=True)
trace=engine.trace;fail=trace['failure'];assert fail is not None
fail_index=121+fail['index']
counts=Counter(reason for trial in fail['trials'] for reason in trial['rejection_reasons'])
# Inspect sigma projection failure using actual camera geometry.
for trial in fail['trials']:
    sig=engine.sigma(trial['xp'],trial['Pp'])
    trial['invalid_sigma_by_camera']={o['camera_id']:sum(not np.isfinite(project(o['camera_id'],s[:3])).all() for s in sig) for o in source[fail_index]['observations']}
report=dict(failed_episode=[121,208],failure_frame=fail_index,failure_time_s=fail['timestamp_s'],reasons=dict(counts),failure=fail,warning='Calibration and synchronization unverified; hypotheses are not ground truth')
(OUT/'failure_report.json').write_text(json.dumps(clean(report),indent=2,allow_nan=False))
(OUT/'failed_episode_trace.json').write_text(json.dumps(clean(trace),allow_nan=False))
print('FAILURE',fail_index,fail['timestamp_s'],counts,flush=True)
lookup={}
def attach(start,data):
    nodes=data['hypothesis_nodes'];history=data['imm_history']
    for k,h in enumerate(history):lookup[start+k]=(nodes,h)
for path in sorted(BASE.glob('episode_*.json')):
    attach(int(path.stem.split('_')[1]),json.loads(path.read_text()))
attach(121,dict(hypothesis_nodes=trace['nodes'],imm_history=trace['history']))
COL={'ground':(255,220,0),'air':(255,80,240),'old':(0,150,255),'final':(80,255,80),'obs':(0,255,255)}
def txt(im,s,xy,col=(235,235,235),scale=.62):cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,col,1,cv2.LINE_AA)
def dashed(im,a,b,color):
    if not np.isfinite([*a,*b]).all() or max(abs(np.r_[a,b]))>1e7:return
    a=np.asarray(a);b=np.asarray(b);length=np.linalg.norm(b-a)
    if length<1:return
    # Clip before dashing to avoid huge offscreen line loops.
    ok,aa,bb=cv2.clipLine((0,0,im.shape[1],im.shape[0]),tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)))
    if not ok:return
    a=np.array(aa,float);b=np.array(bb,float);length=np.linalg.norm(b-a)
    for d in np.arange(0,length,13):
        u=a+(b-a)*d/max(length,1);v=a+(b-a)*min(d+7,length)/max(length,1)
        cv2.line(im,tuple(u.astype(int)),tuple(v.astype(int)),color,2,cv2.LINE_AA)
def paths_at(i):
    if i not in lookup:return [],None
    nodes,h=lookup[i];paths=[]
    for mode in ['ground','air']:
        bb=[b for b in h.get('beam',[]) if b['mode']==mode]
        if not bb:continue
        best=max(bb,key=lambda b:b['score']);ix=best['node'];points=[]
        while ix is not None and len(points)<20:
            n=nodes[ix];points.append(n['x'][:3]);ix=n['parent']
        paths.append((mode,list(reversed(points))))
    return paths,h
caps=[cv2.VideoCapture('/home/hasan/Downloads/full_match_'+cam+'.mp4') for cam in ['cam1','cam2']]
fps=1/(source[1]['timestamp_s']-source[0]['timestamp_s']);positions=[];rates=[]
for cap in caps:
    assert cap.isOpened();rate=cap.get(cv2.CAP_PROP_FPS);rates.append(rate)
    pos=round(source[0]['timestamp_s']*rate);cap.set(cv2.CAP_PROP_POS_FRAMES,pos);positions.append(pos)
full=cv2.VideoWriter(str(OUT/'overview_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,1080))
focus=cv2.VideoWriter(str(OUT/'failure_raw.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/2,(1920,1080))
assert full.isOpened() and focus.isOpened()
focus_count=0
for i,r in enumerate(source):
    canvas=np.zeros((1080,1920,3),np.uint8);paths,h=paths_at(i)
    for ci,cam in enumerate(['cam1','cam2']):
        cap=caps[ci];target=round(r['timestamp_s']*rates[ci])
        while positions[ci]<target:
            if not cap.grab():raise RuntimeError('decode grab failed')
            positions[ci]+=1
        ok,im=cap.read();positions[ci]+=1
        if not ok:raise RuntimeError('decode read failed')
        measurement=next((o for o in r['observations'] if o['camera_id']==cam),None)
        marks=[]
        if measurement:marks.append(('obs',np.array(measurement['pixel_xy'])))
        old=merged[i].get('xyz_m')
        if old is not None:marks.append(('old',project(cam,old)))
        off=merged[i].get('offline')
        if off:marks.append(('final',project(cam,off['smoothed_x'][:3])))
        path_pixels=[(mode,[project(cam,x) for x in points]) for mode,points in paths]
        view=cv2.resize(im,(960,540));sx=960/im.shape[1];sy=540/im.shape[0]
        center=measurement['pixel_xy'] if measurement else (project(cam,old) if old is not None else np.array([im.shape[1]/2,im.shape[0]/2]))
        if not np.isfinite(center).all():center=np.array([im.shape[1]/2,im.shape[0]/2])
        cw,ch=640,480;x0=int(np.clip(center[0]-cw/2,0,im.shape[1]-cw));y0=int(np.clip(center[1]-ch/2,0,im.shape[0]-ch))
        zoom=cv2.resize(im[y0:y0+ch,x0:x0+cw],(480,360))
        for target_im,transform in [(view,lambda uv:np.array(uv)*[sx,sy]),(zoom,lambda uv:(np.array(uv)-[x0,y0])*.75)]:
            for mode,points in path_pixels:
                pts=[transform(v) for v in points]
                for a,b in zip(pts,pts[1:]):dashed(target_im,a,b,COL[mode])
                if pts and np.isfinite(pts[-1]).all() and 0<=pts[-1][0]<target_im.shape[1] and 0<=pts[-1][1]<target_im.shape[0]:
                    cv2.circle(target_im,tuple(np.rint(pts[-1]).astype(int)),9,COL[mode],2)
            for kind,uv in marks:
                q=transform(uv)
                if np.isfinite(q).all() and 0<=q[0]<target_im.shape[1] and 0<=q[1]<target_im.shape[0]:
                    cv2.drawMarker(target_im,tuple(np.rint(q).astype(int)),COL[kind],cv2.MARKER_CROSS,20 if kind=='obs' else 13,2)
        txt(view,f'{cam} | ball '+('VISIBLE' if measurement else 'NOT OBSERVED'),(15,28))
        canvas[:540,ci*960:(ci+1)*960]=view
        canvas[570:930,ci*480:(ci+1)*480]=zoom
        txt(canvas,f'{cam} detail (crop follows measurement / baseline)',(ci*480+10,555),scale=.48)
    txt(canvas,f'Source {r["timestamp_s"]:.3f}s | frame {i} / {len(source)-1}',(985,580))
    failing=121<=i<=208
    status=('FAILED: baseline fallback' if i>=fail_index else 'Hypotheses active; episode later fails') if failing else ('Offline selected + smoothed' if merged[i].get('offline_applied') else 'Baseline / waiting for initialization')
    txt(canvas,status,(985,620),(80,100,255) if failing else (100,255,100))
    if h:
        prob=h['probabilities'];txt(canvas,f'IMM weights: ground {prob[0]:.3f} | air {prob[1]:.3f}',(985,660))
    else:txt(canvas,'No live hypothesis paths at this frame',(985,660))
    if failing:
        txt(canvas,f'All paths rejected at frame {fail_index}',(985,700),(80,100,255))
        txt(canvas,f'source time {fail["timestamp_s"]:.3f}s',(985,735))
        txt(canvas,'Rejection counts: '+str(dict(counts)),(985,775),scale=.45)
        txt(canvas,'No fabricated continuation after rejection',(985,815),scale=.55)
    else:
        txt(canvas,'Dashed: best surviving path of EACH mode',(985,710),scale=.55)
        txt(canvas,'Green: selected offline state (when available)',(985,750),scale=.55)
    for k,(label,key) in enumerate([('YELLOW + : actual ball observation','obs'),('ORANGE + : baseline UKF / fallback','old'),('GREEN + : offline selected + smoothed','final'),('CYAN dashed : ground hypothesis','ground'),('MAGENTA dashed : air hypothesis','air')]):
        txt(canvas,label,(20+(k%2)*650,960+(k//2)*32),COL[key],.57)
    txt(canvas,'Calibration / sync UNVERIFIED | player model inactive | no new inference',(985,875),scale=.48)
    txt(canvas,'Hypotheses are predictions, not ground truth',(985,910),scale=.55)
    full.write(canvas)
    if 71<=i<=258:focus.write(canvas);focus_count+=1
    if i in [121,fail_index-1,fail_index,208]:cv2.imwrite(str(OUT/f'frame_{i:04d}.jpg'),canvas)
    if i%100==0:print('render',i,'/',len(source),flush=True)
full.release();focus.release()
for cap in caps:cap.release()
for name,outname in [('overview','imm_overview.mp4'),('failure','failed_interval_half_speed.mp4')]:
    raw=OUT/(name+'_raw.mp4');dest=OUT/outname
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(raw),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
    cap=cv2.VideoCapture(str(dest));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==(len(source) if name=='overview' else focus_count)
    raw.unlink()
print('DONE',OUT,flush=True)
