"""Separate raw camera ground projections from3D UKF; no inference/filter changes."""
import argparse,csv,json,sys,os
from pathlib import Path
from collections import Counter
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--masked',action='store_true');p.add_argument('--name');args=p.parse_args()
base=args.input;folder=base/(args.name or ('ball_3d_ukf_v1_masked' if args.masked else 'ball_3d_ukf_v1'))
def load(p):return [json.loads(x) for x in p.read_text().splitlines()]
rows=load(folder/'frames.jsonl');a=load(base/'cam1/raw.jsonl');b=load(base/'cam2/raw.jsonl');cfg=json.loads((folder/'config.json').read_text());conf=json.loads((base/'config.json').read_text());os.environ['KEYPOINT_TARGET_DATE']=conf['keypoint_date']
geo=CameraGeometry.load()
C1=(255,190,30);C2=(0,150,255);UKF=(255,60,255);PRED=(0,230,255);WHITE=(230,230,230);GRAY=(105,105,105)
def text(im,s,x,y,c=WHITE,scale=.61):cv2.putText(im,s,(x,y),0,scale,c,1,cv2.LINE_AA)
def project(cam,xyz):
    xyz=np.array(xyz,float);xyz[2]/=geo.z_height_sign;m=geo.models[cam]
    return cv2.projectPoints(xyz.reshape(1,3),cv2.Rodrigues(m.world_to_cam[:3,:3])[0],m.world_to_cam[:3,3],m.K,m.dist)[0].reshape(2)/4
names={'initialized':'STEREO INITIALIZATION','observed_both':'TWO CAMERA UPDATE','observed_single':'ONE CAMERA UPDATE','predicted':'PHYSICS PREDICTION ONLY','missing':'NO TRUSTED POSITION'}
colors={'initialized':(0,220,0),'observed_both':(0,220,0),'observed_single':(255,170,0),'predicted':PRED,'missing':GRAY}
events=[];previous=None;last_event=None;history=[[],[],[]]
writer=cv2.VideoWriter(str(folder/'explained_comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1440));assert writer.isOpened()
def mapdot(im,xy,j,color,label):
    if xy is None:return
    origin=20+j*640;x,y=origin+20+xy[0]/42*580,655+xy[1]/23.3*300
    # Clip display only; explicitly mark raw ground projections outside the court.
    outside=not(origin+20<=x<=origin+600 and 655<=y<=955)
    x=int(np.clip(x,origin+20,origin+600));y=int(np.clip(y,655,955))
    cv2.drawMarker(im,(x,y),color,cv2.MARKER_TILTED_CROSS if outside else cv2.MARKER_CROSS,18,2)
    text(im,label+(' OUTSIDE' if outside else ''),int(np.clip(x+12,origin+20,origin+440)),max(645,y-12),color,.5)
for index,(r,one,two) in enumerate(zip(rows,a,b)):
    assert r['frame_idx']==one['frame_idx']==two['frame_idx'];frame=r['frame_idx'];t=r['timestamp_s'];im=np.zeros((1440,1920,3),np.uint8)
    masked=bool(cfg.get('mask_cam2_seconds') and cfg['mask_cam2_seconds'][0]<=t<=cfg['mask_cam2_seconds'][1])
    key=(r['status'],tuple(r['used_cameras']),r['mode'],tuple(r['boundary_axes']))
    if key!=previous:
        event=dict(frame_idx=frame,time_s=t,status=r['status'],used_cameras=','.join(r['used_cameras']),motion=r['mode'],boundary_axes=','.join(map(str,r['boundary_axes'])),rejections=json.dumps(r['rejected']))
        events.append(event);last_event=event;previous=key
    for j,(cam,raw,color) in enumerate([('cam1',one,C1),('cam2',two,C2)]):
        thumb=cv2.imread(str(base/cam/f'{frame:06d}.jpg'));assert thumb is not None
        # Saved previews already carry detections; add unambiguous camera-colored circles.
        if raw['ball_detection']:
            uv=np.array(raw['ball_detection']['center'])/4;pt=tuple(np.rint(uv).astype(int));cv2.circle(thumb,pt,13,color,2);text(thumb,cam.upper()+' DET',max(5,min(uv[0]+15,810)).__int__(),max(55,int(uv[1])-15),color,.55)
        if r['xyz_m'] is not None:
            uv=project(cam,r['xyz_m'])
            if np.isfinite(uv).all() and 0<=uv[0]<960 and 0<=uv[1]<540:
                pt=tuple(np.rint(uv).astype(int));cv2.drawMarker(thumb,pt,UKF,cv2.MARKER_CROSS,24,2)
                if not r['real_observation']:cv2.circle(thumb,pt,18,PRED,2)
        cv2.rectangle(thumb,(0,505),(960,540),(15,15,15),-1)
        state='USED' if cam in r['used_cameras'] else 'WITHHELD' if cam=='cam2' and masked else 'REJECTED / NOT USED' if raw['ball_detection'] else 'NO DETECTION'
        text(thumb,cam.upper()+': '+state+' | magenta cross = UKF projection',15,529,color,.58)
        im[:540,j*960:(j+1)*960]=thumb
    text(im,'CAM1 = cyan circle     CAM2 = orange circle     UKF = magenta cross     yellow ring = prediction only',25,577,WHITE,.7)
    for j,(title,color) in enumerate([('CAM1 - RAW GROUND PROJECTION',C1),('CAM2 - RAW GROUND PROJECTION',C2),('UKF - 3D POSITION / TOP VIEW',UKF)]):
        origin=20+j*640;text(im,title,origin+15,620,color,.63)
        cv2.rectangle(im,(origin+20,655),(origin+600,955),GRAY,2);cv2.line(im,(origin+310,655),(origin+310,955),GRAY,1)
        cv2.circle(im,(origin+310,805),45,GRAY,1)
        xy=([one,two][j]['ball_detection']['world_xy'] if [one,two][j]['ball_detection'] else None) if j<2 else r['xy_m']
        history[j].append(xy)
        # Same-time faint references on UKF panel allow direct comparison.
        if j==2:
            for raw,col,name in [(one,C1,'C1'),(two,C2,'C2')]:mapdot(im,raw['ball_detection']['world_xy'] if raw['ball_detection'] else None,j,col,name)
        for p1,p2 in zip(history[j][-16:-1],history[j][-15:]):
            if p1 is not None and p2 is not None and all(0<=p[0]<=42 and 0<=p[1]<=23.3 for p in [p1,p2]):
                pts=[(round(origin+20+p[0]/42*580),round(655+p[1]/23.3*300)) for p in [p1,p2]];cv2.line(im,*pts,tuple(int(x*.5) for x in color),1)
        mapdot(im,xy,j,color,'UKF' if j==2 else 'C'+str(j+1))
        note='Ground assumption: airborne ball shifts this point' if j<2 else ('height=%.2fm'%r['xyz_m'][2] if r['xyz_m'] else 'No trusted3D position')
        text(im,note,origin+15,986,color,.51)
    statecolor=colors[r['status']];text(im,f't={t:.3f}s | frame={frame} | '+names[r['status']],25,1033,statecolor,.77)
    text(im,'UKF inputs: '+(', '.join(r['used_cameras']) or 'none')+' | motion model: '+r['mode'].upper(),25,1074,UKF,.7)
    gap=r['gap_since_stereo_s'];sig=r['position_sigma_m'];v=r['velocity_mps']
    text(im,f'Last stereo: {gap:.3f}s ago' if gap is not None else 'Waiting for consistent stereo initialization',25,1113)
    text(im,('Velocity XYZ: '+str(np.round(v,2))+' m/s') if v is not None else 'Velocity: not displayed without trusted position',25,1152)
    text(im,('Position sigma: %.3fm'%sig) if sig is not None else 'Position uncertainty: unavailable',25,1191)
    text(im,'Mode/status changed at %.3fs'%last_event['time_s'],25,1230)
    event=r.get('motion_event');pending=r.get('maneuver_candidates',{})
    text(im,'MANEUVER: '+('CONFIRMED' if event and event['accepted'] else str(pending) if pending else 'none'),975,1260,PRED,.55)
    reasons=[o['camera_id']+': '+o['reason'] for o in r['rejected']]
    text(im,'Rejections: '+('; '.join(reasons) or 'none'),975,1113,WHITE,.55)
    text(im,'Boundary axes: '+(str(r['boundary_axes']) if r['boundary_axes'] else 'none')+' (0=X, 1=Y, 2=height)',975,1152,WHITE,.55)
    explanation={'initialized':'Enough consistent stereo samples: fit position and velocity.','observed_both':'Both pixel observations passed the innovation gate.','observed_single':'Only the named camera corrected the3D state.','predicted':'No accepted pixels: previous velocity + gravity continue.','missing':'Initialization / time / uncertainty conditions are not met.'}[r['status']]
    text(im,explanation,975,1074,statecolor,.52)
    text(im,'Prediction <=0.6s; stereo support age <=1.2s; sigma <=3m',975,1191,WHITE,.55)
    text(im,'Airborne -> gravity; ground -> zero vertical motion',975,1230,WHITE,.55)
    text(im,'Calibration / camera synchronization unverified. Camera map points assume ball is on the ground.',25,1280,GRAY,.6)
    # Whole-clip status timeline. Cursor marks current frame.
    for k,rr in enumerate(rows):
        x0=25+round(k/len(rows)*1870);x1=25+round((k+1)/len(rows)*1870)
        cv2.rectangle(im,(x0,1310),(x1,1338),colors[rr['status']],-1)
    cursor=25+round(index/len(rows)*1870);cv2.line(im,(cursor,1300),(cursor,1348),WHITE,2)
    text(im,'TIMELINE: green=stereo update | cyan=single view | yellow=prediction | gray=missing',25,1380,WHITE,.6)
    writer.write(im)
    if index in [20,25,125,250,375]:cv2.imwrite(str(folder/f'explained_{frame}.jpg'),im)
writer.release()
with (folder/'behavior_transitions.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
cap=cv2.VideoCapture(str(folder/'explained_comparison.mp4'));n=0
while cap.read()[0]:n+=1
cap.release();assert n==len(rows)
print(json.dumps(dict(video=str(folder/'explained_comparison.mp4'),frames=n,transition_count=len(events),statuses=Counter(r['status'] for r in rows)),indent=2))
