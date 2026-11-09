"""Replay pixel detections through physical3D UKF; leaves source labels untouched."""
import sys,os,json,argparse,hashlib
from pathlib import Path
from dataclasses import asdict
from collections import Counter
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--mask-cam2',nargs=2,type=float);p.add_argument('--name');args=p.parse_args();base=args.input
out=base/(args.name or ('ball_3d_ukf_v1_masked' if args.mask_cam2 else 'ball_3d_ukf_v1'));out.mkdir(exist_ok=True)
config=json.loads((base/'config.json').read_text());os.environ['KEYPOINT_TARGET_DATE']=config['keypoint_date']
geo=CameraGeometry.load()
def project(cam,p):
    xyz=np.array(p,float).copy();xyz[2]/=geo.z_height_sign
    m=geo.models[cam];R=m.world_to_cam[:3,:3];T=m.world_to_cam[:3,3]
    depth=(R@xyz+T)[2]
    if depth<=.01:return np.array([np.nan,np.nan])
    return cv2.projectPoints(xyz.reshape(1,3),cv2.Rodrigues(R)[0],T,m.K,m.dist)[0].reshape(2)
def load(p):return [json.loads(s) for s in p.read_text().splitlines()]
a=load(base/'cam1/raw.jsonl');b=load(base/'cam2/raw.jsonl')
stereo_path=base/'triangulation_iter20_groundclamp_refined_reproj100_vs_kf2d/frames.json'
if not stereo_path.exists():stereo_path=base/'triangulation_iter20_groundclamp_refined_reproj100/frames.json'
assert stereo_path.is_file(),stereo_path
stereo={r['frame_idx']:r for r in json.loads(stereo_path.read_text())}
old={r['frame_idx']:r for r in load(base/'birdseye_kalman_v2_bounds/frames.jsonl')}
tr=Ball3DUKF(project);rows=[];counts=Counter()
writer=cv2.VideoWriter(str(out/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1080));assert writer.isOpened()
def text(im,s,x,y,color=(235,235,235)):cv2.putText(im,s,(x,y),0,.58,color,1,cv2.LINE_AA)
def point(xy):return (round(40+xy[0]/42*880),round(610+xy[1]/23.3*430))
for one,two in zip(a,b):
    assert one['frame_idx']==two['frame_idx'];f=one['frame_idx'];obs=[]
    for cam,r in [('cam1',one),('cam2',two)]:
        d=r['ball_detection']
        if d and not (cam=='cam2' and args.mask_cam2 and args.mask_cam2[0]<=one['source_seconds']<=args.mask_cam2[1]):obs.append(dict(camera_id=cam,pixel_xy=d['center'],confidence=d['confidence']))
    s=stereo[f];seed=None
    if s['accepted'] and len(obs)==2:
        seed=s['xyz_world'][:2]+[s['height_m']]
    r=tr.step(one['source_seconds'],obs,seed);r.update(frame_idx=f,observations=obs);rows.append(r)
    counts['maneuver_updates']+=bool(r.get('motion_event') and r['motion_event']['accepted']);counts[r['status']]+=1;counts['position_frames']+=r['xy_m'] is not None;counts['boundary_frames']+=bool(r['boundary_axes'])
    im=np.zeros((1080,1920,3),np.uint8)
    for k,cam in enumerate(['cam1','cam2']):
        thumb=cv2.imread(str(base/cam/f'{f:06d}.jpg'));assert thumb is not None
        if r['xyz_m'] is not None:
            uv=project(cam,r['xyz_m'])/4
            if np.isfinite(uv).all() and 0<=uv[0]<960 and 0<=uv[1]<540:cv2.drawMarker(thumb,tuple(np.rint(uv).astype(int)),(255,50,255),cv2.MARKER_CROSS,20,2)
        im[:540,k*960:(k+1)*960]=thumb
    text(im,'3D UKF: magenta=real pixel update yellow=prediction | white=previous2D KF',25,575)
    if args.mask_cam2 and args.mask_cam2[0]<=one['source_seconds']<=args.mask_cam2[1]:text(im,'CAM2 WITHHELD FROM FILTER (CONTROLLED OCCLUSION TEST)',990,525,(0,220,255))
    cv2.rectangle(im,(40,610),(920,1040),(140,140,140),2)
    for xy,col in [(old[f]['xy_m'],(240,240,240)),(s['xyz_world'][:2] if s['accepted'] else None,(255,150,0)),(r['xy_m'],(255,50,255) if r['real_observation'] else (0,220,255))]:
        if xy is not None:
            px=point(xy)
            if 20<=px[0]<=940 and 590<=px[1]<=1060:cv2.circle(im,px,8,col,2)
    lines=[f't={one["source_seconds"]:.3f}s frame={f}',f'status={r["status"]} cameras={r["used_cameras"]}',f'mode={r["mode"]}',f'XYZ={np.round(r["xyz_m"],3) if r["xyz_m"] else None}',f'velocity={np.round(r["velocity_mps"],2) if r["velocity_mps"] else None}',f'position sigma={r["position_sigma_m"]}',f'since stereo={r["gap_since_stereo_s"]}',f'rejected={len(r["rejected"])}','Gravity=9.81m/s2; no guessed bounce','Single-view depth limited to1.2s','Blue=raw triangulation, white=old2D','Calibration and sync unverified; no metric GT']
    for i,line in enumerate(lines):text(im,line,970,615+i*35)
    writer.write(im)
    if f-a[0]['frame_idx'] in [20,125,250,375]:cv2.imwrite(str(out/f'preview_{f}.jpg'),im)
writer.release()
(out/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
inputs=[base/'cam1/raw.jsonl',base/'cam2/raw.jsonl',stereo_path,base/'config.json']
(out/'config.json').write_text(json.dumps(dict(tracker=asdict(tr.config),source=str(base),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},production_wired=False,mask_cam2_seconds=args.mask_cam2,measurement='original distorted pixels; stereo only initializes/reacquires and releases ground mode'),indent=2))
cap=cv2.VideoCapture(str(out/'comparison.mp4'));n=0
while cap.read()[0]:n+=1
cap.release();assert n==len(rows)
summary=dict(counts=counts,video_frames_verified=n,warning='Coverage is not accuracy; stereo seeds share same calibration and unverified sync.')
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(out)
