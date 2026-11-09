"""Audit paired goal corners and subtract mouths from observed end guides.

No detector inference, annotation edits, camera recalibration or tracker changes.
"""
import os,sys,json,hashlib,argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src')]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.wall_geometry import build_geometry,cut_goal_opening,load_environment,uncertain_contact_proposals
p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path,default=ROOT/'tools/wall_annotation/goal_review/annotations.json');p.add_argument('--output',type=Path,default=ROOT/'outputs/evaluation/physical_walls_goals_v2');a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
raw=a.annotations.read_bytes();marks=json.loads(raw);(a.output/'annotations_snapshot.json').write_bytes(raw)
idx={cam:{q['id']:np.array([q['x'],q['y']]) for q in c['points']} for cam,c in marks['cameras'].items()}
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()

def project(cam,x):
 m=g.models[cam];q=np.array(x,float);q[2]/=g.z_height_sign
 return cv2.projectPoints(q.reshape(1,3),cv2.Rodrigues(m.world_to_cam[:3,:3])[0],m.world_to_cam[:3,3],m.K,m.dist)[0].ravel()

def ground(cam,uv):
 m=g.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3];o=-R.T@t
 uv=cv2.undistortPointsIter(np.array(uv,float).reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).ravel()
 ray=R.T@np.r_[uv,1.];scale=-o[2]/ray[2]
 if scale<=0:raise ValueError('Ground point behind camera')
 return (o+scale*ray)[:2]

corners={}
for i in range(1,9):
 key=f'K{i:02d}';cams=[cam for cam in ['cam1','cam2'] if key in idx[cam]]
 if len(cams)!=2:raise ValueError(f'{key}: paired cameras required for this audit')
 seed=g.triangulate_ball_point(tuple(idx['cam1'][key]),tuple(idx['cam2'][key]));seed=np.array(seed);seed[2]=g.world_z_to_height(seed[2])
 def residual(x):return np.concatenate([project(cam,x)-idx[cam][key] for cam in cams])
 opt=least_squares(residual,seed);is_ground=i<=4
 fit=least_squares(lambda xy:residual(np.r_[xy,0.]),opt.x[:2]) if is_ground else opt
 if not opt.success or not fit.success:raise ValueError(f'{key}: optimizer did not converge')
 xyz=np.r_[fit.x,0.] if is_ground else fit.x
 errors={cam:float(np.linalg.norm(project(cam,xyz)-idx[cam][key])) for cam in cams}
 percam={cam:ground(cam,idx[cam][key]).tolist() for cam in cams} if is_ground else {}
 spread=float(np.linalg.norm(np.subtract(*percam.values()))) if is_ground else None
 # Explicit 8px perturbation sensitivity plus camera disagreement; not posterior.
 sensitivity=0.
 if is_ground:
  for cam in cams:
   uv=idx[cam][key];J=np.column_stack([(ground(cam,uv+np.eye(2)[k])-ground(cam,uv-np.eye(2)[k]))/2 for k in range(2)])
   sensitivity=max(sensitivity,float(np.linalg.norm(J,2)*8))
 corners[key]=dict(xyz_m=xyz.tolist(),free_xyz_m=opt.x.tolist(),ground_constrained=is_ground,
                   reprojection_px=errors,per_camera_ground_xy_m=percam,camera_ground_disagreement_m=spread,
                   sensitivity_envelope_m=max(.1,sensitivity,spread or 0.),verified=False)

audit=json.loads((ROOT/'outputs/evaluation/wall_ground_audit_20261105_v1/points.json').read_text())
config=build_geometry(audit);goals=[]
for name,lower,upper,wall in [('goal_1',['K01','K02'],['K05','K06'],'end_x_low'),('goal_2',['K03','K04'],['K07','K08'],'end_x_high')]:
 points=[corners[k]['xyz_m'] for k in lower+upper];posts=np.array(points[:2])
 row=next(r for r in config['surfaces'] if r['surface']['surface_id']==wall)
 ends=np.array([row['surface']['start'],row['surface']['end']]);tangent=(ends[1]-ends[0])/np.linalg.norm(ends[1]-ends[0])
 # Opening uncertainty is along the wall, never total 2-D depth uncertainty.
 # A poor perpendicular calibration must not erase metres of side wall.
 margin=.1
 for key,post in zip(lower,posts):
  for cam in ['cam1','cam2']:
   uv=idx[cam][key];xy=ground(cam,uv)
   J=np.column_stack([(ground(cam,uv+np.eye(2)[k])-ground(cam,uv-np.eye(2)[k]))/2 for k in range(2)])
   margin=max(margin,abs(float((xy-post[:2])@tangent)),float(np.linalg.norm(tangent@J)*8))
 pieces=cut_goal_opening(row,posts[:,:2],margin)
 config['surfaces']=[r for r in config['surfaces'] if r is not row]+pieces
 goals.append(dict(goal_id=name,lower_ids=lower,upper_ids=upper,corners_xyz_m=points,
                   width_m=float(np.linalg.norm(posts[0,:2]-posts[1,:2])),
                   top_heights_m=[corners[k]['xyz_m'][2] for k in upper],
                   opening_margin_m=margin,wall_piece_count=len(pieces),verified=False))
config.update(goal_annotation_sha256=hashlib.sha256(raw).hexdigest(),goals=goals)
config['notes']=[n for n in config['notes'] if 'End boundaries disabled' not in n]
config['notes']+=['Goal openings expanded by camera disagreement/sensitivity envelope.',
                  'End guides may disagree with posts: mismatch enlarges wall band; calibration remains unverified.',
                  'Not integrated with IMM or smoothing; V5 and V9 unchanged.']
(a.output/'physical_walls.json').write_text(json.dumps(config,indent=2))
(a.output/'goal_audit.json').write_text(json.dumps(dict(corners=corners,goals=goals,annotation_sha256=config['goal_annotation_sha256']),indent=2))
# Diagnostic only: can the uncertain geometry propose a bounce before the known loss?
frames=ROOT/'outputs/evaluation/imm_player_guarded_scene915_60s_v9/frames.jsonl'
if frames.exists():
 rows=[json.loads(l) for l in frames.read_text().splitlines()];r=min(rows,key=lambda r:abs(r['timestamp_s']-967.20648))
 x=r['offline']['smoothed_x'];proposals=uncertain_contact_proposals(load_environment(config),x,.6)
 (a.output/'scene967_proposals.json').write_text(json.dumps(dict(seed_time_s=r['timestamp_s'],seed_x=x,horizon_s=.6,proposals=proposals,warning='Geometry diagnostic, not final trajectory or measured collision.'),indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig=plt.figure(figsize=(14,6));ax=fig.add_subplot(121);az=fig.add_subplot(122,projection='3d')
ax.plot([0,42,42,0,0],[0,0,23.3,23.3,0],':',color='gray',label='Playing lines')
az.plot([0,42,42,0,0],[0,0,23.3,23.3,0],[0]*5,color='gray')
for row in config['surfaces']:
 s=row['surface'];ends=np.array([s['start'],s['end']]);n=np.array(s['inward_normal']);sigma=s['position_sigma_m']
 ax.plot(*ends.T,color='tab:blue');band=np.concatenate([ends+n*sigma,(ends-n*sigma)[::-1]])
 ax.fill(*band.T,color='tab:blue',alpha=.12)
 az.plot(ends[:,0],ends[:,1],[0,0],color='tab:blue')
for goal,color in zip(goals,['tab:red','tab:green']):
 points=np.array(goal['corners_xyz_m']);ax.plot(points[:2,0],points[:2,1],color=color,linewidth=4,label=goal['goal_id']+' mouth (no wall)')
 for j in range(2):
  seg=points[[j,j+2]];az.plot(*seg.T,color=color,linewidth=3)
 az.plot(*points[2:].T,color=color,linewidth=3)
for k,c in corners.items():
 q=c['xyz_m'];az.text(*q,k,fontsize=7)
ax.set_aspect('equal');ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_xlabel('X m');ax.set_ylabel('Y m');ax.set_title('Physical walls with expanded goal openings')
az.set_xlabel('X m');az.set_ylabel('Y m');az.set_zlabel('Z m');az.set_zlim(0,4);az.set_box_aspect((42,23.3,8));az.set_title('Measured corners; no forced standard goal size')
fig.tight_layout();fig.savefig(a.output/'walls_and_goals.png',dpi=150)
# Overlay projected fitted corners against raw clicks, one composite per camera.
for cam in ['cam1','cam2']:
 im=cv2.imread(str(a.annotations.parent/marks['cameras'][cam]['image']));assert im is not None
 for k,c in corners.items():
  rawuv=np.rint(idx[cam][k]).astype(int);fituv=np.rint(project(cam,c['xyz_m'])).astype(int)
  cv2.drawMarker(im,tuple(rawuv),(0,255,255),cv2.MARKER_CROSS,24,2)
  cv2.circle(im,tuple(fituv),10,(0,255,0),2);cv2.line(im,tuple(rawuv),tuple(fituv),(0,0,255),2)
  cv2.putText(im,k,tuple(rawuv+[15,-12]),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
 cv2.imwrite(str(a.output/(cam+'_goal_overlay.jpg')),cv2.resize(im,(1920,1080)))
print(json.dumps(dict(output=str(a.output),goals=goals,active_walls=len(config['surfaces'])),indent=2))
