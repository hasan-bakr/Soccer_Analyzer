"""Project camera-local wall marks to the ground; never infer correspondences."""
import sys,os,json,hashlib,argparse
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
d=json.loads(a.input.read_text());rows=[]
for cam,c in d['cameras'].items():
 m=g.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3];origin=-R.T@t
 def ground(uv):
  und=cv2.undistortPointsIter(np.array(uv,float).reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).ravel()
  ray=R.T@np.r_[und,1.];scale=-origin[2]/ray[2]
  if scale<=0:raise ValueError('Ground intersection behind camera')
  return (origin+scale*ray)[:2]
 for q in c['points']:
  uv=np.array([q['x'],q['y']]);xy=ground(uv)
  J=np.column_stack([(ground(uv+np.eye(2)[k])-ground(uv-np.eye(2)[k]))/2 for k in range(2)])
  # Explicit sensitivity assumption, not calibrated annotation confidence.
  covariance=J@J.T*8**2+np.eye(2)*.10**2
  rows.append(dict(camera_id=cam,id=q['id'],pixel_xy=uv.tolist(),ground_xy_m=xy.tolist(),
   covariance_m2=covariance.tolist(),sigma_max_m=float(np.sqrt(np.linalg.eigvalsh(covariance).max()))))
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'points.json').write_text(json.dumps(dict(points=rows,source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
 note='Camera-local marks; equal IDs are NOT triangulated. No wall topology or height inferred. 8px sensitivity assumption.',verified=False),indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(13,8));ax.plot([0,42,42,0,0],[0,0,23.3,23.3,0],color='gray',label='Playing lines')
for cam,color in [('cam1','tab:blue'),('cam2','tab:orange')]:
 rr=[q for q in rows if q['camera_id']==cam];xy=np.array([q['ground_xy_m'] for q in rr]);ax.scatter(*xy.T,c=color,label=cam)
 for q in rr:ax.annotate(q['id'],q['ground_xy_m'],color=color,fontsize=8)
ax.axis('equal');ax.grid(alpha=.2);ax.legend();ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');fig.tight_layout();fig.savefig(a.output/'ground_marks.png',dpi=140);plt.close(fig)
print(json.dumps(dict(points=len(rows),output=str(a.output),max_sensitivity_sigma_m=max(q['sigma_max_m'] for q in rows)),indent=2))
