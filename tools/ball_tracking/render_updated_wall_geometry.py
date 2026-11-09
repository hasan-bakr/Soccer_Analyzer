"""Render latest edited marks using explicit end-wall chains, without tracking."""
import os,sys,json,argparse,hashlib
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src')]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.wall_geometry import cut_goal_opening
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
f=ROOT/'tools/wall_annotation/wall_sides_cut_firstframe';raw=(f/'annotations.json').read_bytes();d=json.loads(raw);reg=json.loads((f/'transfer_report.json').read_text());config=json.loads((ROOT/'outputs/evaluation/physical_walls_goals_v3/physical_walls.json').read_text())
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
def old_pixel(cam,uv):
 H=np.asarray(reg['cameras'][cam]['old_to_new_pixel_homography']);return cv2.perspectiveTransform(np.asarray(uv,float).reshape(1,1,2),np.linalg.inv(H)).ravel()
idx={cam:{q['id']:old_pixel(cam,[q['x'],q['y']]) for q in v['points']} for cam,v in d['cameras'].items()}
def ground(cam,uv):
 m=g.models[cam];R=m.world_to_cam[:3,:3];o=-R.T@m.world_to_cam[:3,3]
 u=cv2.undistortPointsIter(np.asarray(uv,float).reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).ravel();ray=R.T@np.r_[u,1.];scale=-o[2]/ray[2]
 if scale<=0:raise ValueError('Ground intersection behind camera')
 return (o+scale*ray)[:2]
def project(cam,x):
 m=g.models[cam];q=np.array(x,float);q[2]/=g.z_height_sign
 return cv2.projectPoints(q.reshape(1,3),cv2.Rodrigues(m.world_to_cam[:3,:3])[0],m.world_to_cam[:3,3],m.K,m.dist)[0].ravel()
world={cam:{k:ground(cam,uv) for k,uv in pts.items() if k.startswith(('P','D'))} for cam,pts in idx.items()}
corners={};errors={}
for i in range(1,9):
 key=f'K{i:02d}';seed=g.triangulate_ball_point(tuple(idx['cam1'][key]),tuple(idx['cam2'][key]));seed=np.asarray(seed);seed[2]=g.world_z_to_height(seed[2])
 def residual(x):return np.concatenate([project(cam,x)-idx[cam][key] for cam in ['cam1','cam2']])
 opt=least_squares(residual,seed)
 if i<=4:
  opt=least_squares(lambda xy:residual(np.r_[xy,0.]),opt.x[:2]);xyz=np.r_[opt.x,0.]
 else:xyz=opt.x
 if not opt.success:raise ValueError('Goal corner optimization failed')
 corners[key]=xyz;errors[key]=np.linalg.norm(residual(xyz).reshape(2,2),axis=1).tolist()
chains=[('cam1',['P06','P29','P07','P08'],0),('cam2',['P14','P16','P17','P15'],1)]
segments=[]
for cam,keys,gi in chains:
 points=[world[cam][key] for key in keys];lower=config['goals'][gi]['lower_ids'];posts=np.array([corners[k][:2] for k in lower]);margin=config['goals'][gi]['opening_margin_m']
 for j,(a,b) in enumerate(zip(points,points[1:])):
  t=(b-a)/np.linalg.norm(b-a);n=np.array([-t[1],t[0]])
  if n@(np.array([21,11.65])-(a+b)/2)<0:n=-n
  row=dict(surface=dict(surface_id=f'{cam}_end_{j}',start=a.tolist(),end=b.tolist(),inward_normal=n.tolist(),height_m=None,position_sigma_m=.5,restitution=.6,tangential_retention=.9,kind='wall'),enabled=True)
  segments.extend(cut_goal_opening(row,posts,margin) if j==1 else [row])
# Long sides remain prior provisional fits; both end chains use latest clicks.
segments.extend(r for r in config['surfaces'] if r['surface']['surface_id'].startswith('side_'))
fig=plt.figure(figsize=(15,9));ax=fig.add_subplot(111,projection='3d')
ax.plot([0,42,42,0,0],[0,0,23.3,23.3,0],[0]*5,':',color='gray',label='Playing lines / not walls')
for row in segments:
 ends=np.array([row['surface']['start'],row['surface']['end']]);ax.plot(ends[:,0],ends[:,1],[0,0],color='tab:blue',linewidth=3)
for cam,keys,_ in chains:
 for k in keys:
  q=world[cam][k];ax.scatter(q[0],q[1],0,color='tab:blue',s=20);ax.text(q[0],q[1],.15,cam+' '+k,fontsize=8)
for goal,color in zip(config['goals'],['tab:red','tab:green']):
 q=np.array([corners[k] for k in goal['lower_ids']+goal['upper_ids']])
 for pair in [[0,2],[1,3],[2,3]]:ax.plot(*q[pair].T,color=color,linewidth=3)
 ax.plot(q[:2,0],q[:2,1],[0,0],'--',color=color,label=goal['goal_id']+' mouth (open)')
for cam,keys in [('cam1',['P30','D31','P20','P21']),('cam2',['P30','P31','P20','P21'])]:
 for k in keys:
  if k not in world[cam]:continue
  q=world[cam][k];ax.scatter(q[0],q[1],0,color='tab:orange',marker='x',s=40)
# User-confirmed green goal rear references: K04->P21 and K03->P20.
# Draw as uncertain net-depth guides; never turn these into collision walls.
for front,back in [('K04','P21'),('K03','P20')]:
 q=corners[front];r=world['cam2'][back]
 ax.plot([q[0],r[0]],[q[1],r[1]],[0,0],color='darkorange',linestyle='--',linewidth=2)
 ax.text(r[0],r[1],.2,back+' (cam2)',fontsize=8,color='darkorange')
ax.plot([],[],[],color='tab:blue',linewidth=3,label='Provisional wall ground traces');ax.scatter([],[],[],color='tab:orange',marker='x',label='Goal-back references / not collision walls')
ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_zlabel('Z (m)');ax.set_zlim(0,4);ax.set_box_aspect((46,27,10));ax.view_init(elev=30,azim=-57)
ax.set_title('Latest wall chains and 3D goals | geometry preview, not tracker output',pad=18);ax.legend(loc='upper left',fontsize=8)
fig.text(.07,.03,'cam1: P06 > P29 > P07 > P08    |    cam2: P14 > P16 > P17 > P15. Goal mouths stay open.',fontsize=10)
fig.subplots_adjust(left=.01,right=.99,bottom=.08,top=.93);fig.savefig(out/'updated_3d_walls_goals.png',dpi=160)
ax.view_init(elev=90,azim=-90);ax.set_title('Top view | latest end-wall chains');fig.savefig(out/'updated_top_view.png',dpi=160)
(out/'annotations_snapshot.json').write_bytes(raw)
(out/'geometry_preview.json').write_text(json.dumps(dict(annotation_sha256=hashlib.sha256(raw).hexdigest(),chains=[dict(camera_id=c,ids=k) for c,k,_ in chains],corners={k:v.tolist() for k,v in corners.items()},corner_reprojection_px=errors,wall_segments=segments,verified=False,tracker_integrated=False,notes=['New pixels inverse-registered to original calibration image.','Side walls and opening margins retain prior provisional values.','Goal-back points do not define wall depth.']),indent=2))
print(out/'updated_3d_walls_goals.png')
