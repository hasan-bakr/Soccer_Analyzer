"""Preview field lines and wall ground marks under the updated field calibration."""
import os,sys,json,hashlib
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'src')]
from soccer_analyzer.geometry import CameraGeometry
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
f=R/'tools/homography_annotation';d=json.loads((f/'annotations.json').read_text());ref=json.loads((f/'original_keypoints.json').read_text())['points_field'];wf=R/'tools/wall_annotation/wall_sides_cut_firstframe';walls=json.loads((wf/'annotations.json').read_text());cfg=json.loads((R/'outputs/evaluation/physical_walls_goals_v3/physical_walls.json').read_text());out=R/'outputs/evaluation/geometry_point_authority_v12';out.mkdir(parents=True,exist_ok=True)
world={};poses={};report={'verified':False,'tracker_integrated':False,'field_dimensions_m':[42,23.3],'wall_height_m':None,'cameras':{}}
def metric(x):
 x=np.array(x,float);return (x-[40,40])*[42/1760,23.3/932]
for cam,m in g.models.items():
 pts=[p for p in d['cameras'][cam]['points'] if p['id'] in ref and p['id'] not in ['8','9','22','23']];uv=np.array([[p['x'],p['y']] for p in pts]);xy=metric([ref[p['id']] for p in pts]);und=cv2.undistortPointsIter(uv.reshape(-1,1,2),m.K,m.dist,None,m.K,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2);H,_=cv2.findHomography(und,xy,0)
 def ground(p):
  q=cv2.undistortPointsIter(np.array(p,float).reshape(1,1,2),m.K,m.dist,None,m.K,(cv2.TERM_CRITERIA_COUNT,20,0));return cv2.perspectiveTransform(q,H).ravel()
 ok,rv,tv=cv2.solvePnP(np.c_[xy,np.zeros(len(xy))],uv,m.K,m.dist,flags=cv2.SOLVEPNP_ITERATIVE)
 if not ok:raise RuntimeError('Pose failed')
 rot=cv2.Rodrigues(rv)[0];origin=(-rot.T@tv).ravel()
 def ground(uv):
  norm=cv2.undistortPointsIter(np.asarray(uv,float).reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).ravel();ray=rot.T@np.r_[norm,1.];scale=-origin[2]/ray[2]
  if scale<=0:raise RuntimeError('Ground point behind camera')
  return (origin+scale*ray)[:2]
 world[cam]={p['id']:ground([p['x'],p['y']]) for p in walls['cameras'][cam]['points'] if p['id'].startswith(('P','D'))}
 poses[cam]=(rv,tv);pred=cv2.projectPoints(np.c_[xy,np.zeros(len(xy))],rv,tv,m.K,m.dist)[0].reshape(-1,2)
 report['cameras'][cam]={'image_to_metric_homography':H.tolist(),'K':m.K.tolist(),'dist':m.dist.tolist(),'rvec':rv.ravel().tolist(),'tvec':tv.ravel().tolist(),'pose_mean_residual_px':float(np.linalg.norm(pred-uv,axis=1).mean()),'wall_ground_points':{k:v.tolist() for k,v in world[cam].items()}}
# Explicit goal correspondences only; wall P IDs remain camera-local.
goals={}
for k in ['K01','K02','K03','K04','K05','K06','K07','K08']:
 obs={cam:np.array(next([p['x'],p['y']] for p in walls['cameras'][cam]['points'] if p['id']==k)) for cam in poses}
 def residual(q):
  return np.concatenate([cv2.projectPoints(np.array(q,float).reshape(1,3),*poses[c],g.models[c].K,g.models[c].dist)[0].ravel()-obs[c] for c in poses])
 seed=[0 if k in ['K01','K02','K05','K06'] else 42,12,0 if int(k[1:])<=4 else 2]
 if int(k[1:])<=4:
  opt=least_squares(lambda q:residual([q[0],q[1],0]),seed[:2]);q=np.r_[opt.x,0]
 else:q=least_squares(residual,seed).x
 goals[k]=q
# A planar pose may put camera and above-ground objects on negative world Z.
# Define display height toward the camera side of the ground plane.
centers=[(-cv2.Rodrigues(rv)[0].T@tv).ravel() for rv,tv in poses.values()]
height_sign=float(np.sign(np.median([q[2] for q in centers])))
if height_sign==0:raise RuntimeError('Cannot determine upward direction')
report['pose_z_to_display_height_sign']=height_sign
report['goals_pose_xyz']={k:v.tolist() for k,v in goals.items()}
for q in goals.values():q[2]*=height_sign
if any(goals[k][2]<=0 for k in ['K05','K06','K07','K08']):raise RuntimeError('Goal tops must be above ground')
# Reconstruct observed field points in the common ground plane.
# No snapping to a rectangle: retain measured reconstruction and report incompatibilities.
field_xyz={};field_residuals={}
for key in sorted(set(ref)-{'8','9','22','23'},key=int):
 observations={cam:np.array([p['x'],p['y']]) for cam,v in d['cameras'].items() for p in v['points'] if p['id']==key}
 if not observations:continue
 def residual_field(xy):
  return np.concatenate([cv2.projectPoints(np.r_[xy,0.].reshape(1,3),*poses[c],g.models[c].K,g.models[c].dist)[0].ravel()-uv for c,uv in observations.items()])
 opt=least_squares(residual_field,metric(ref[key]),xtol=1e-12,ftol=1e-12,gtol=1e-12)
 field_xyz[key]=np.r_[opt.x,0.];rr=residual_field(opt.x).reshape(-1,2);field_residuals[key]={c:float(np.linalg.norm(q)) for c,q in zip(observations,rr)}
report['field_points_xyz']={k:v.tolist() for k,v in field_xyz.items()};report['field_reprojection_residuals_px']=field_residuals
report['field_fit_status']='unvalidated; individual reconstructed points, not snapped to template'
report['coordinate_scale_prior']='42 x 23.3 m and original template are still used to estimate camera poses; dimensions not independently measured'
# Include all new blind-limit points by ray-ground intersection, without assigning invented distances.
extra_ground={}
for cam,m in g.models.items():
 rv,tv=poses[cam];rot=cv2.Rodrigues(rv)[0];origin=(-rot.T@tv).ravel();extra_ground[cam]={}
 for point in d['cameras'][cam]['points']:
  if point['id'] in ref:continue
  uv=np.array([point['x'],point['y']],float);norm=cv2.undistortPointsIter(uv.reshape(1,1,2),m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,20,0)).ravel();ray=rot.T@np.r_[norm,1.];q=origin-origin[2]/ray[2]*ray
  extra_ground[cam][point['id']]=[float(q[0]),float(q[1]),0.]
report['blind_limit_points_xyz']=extra_ground
segments=[]
# Current user-confirmed end chains. Goal mouth is left open.
for cam,ids,gi in [('cam1',['P06','P29','P07','P08'],0),('cam2',['P14','P16','P17','P15'],1)]:
 from soccer_analyzer.tracking.wall_geometry import cut_goal_opening
 posts=np.array([goals[k][:2] for k in cfg['goals'][gi]['lower_ids']])
 for j,(ka,kb) in enumerate(zip(ids,ids[1:])):
  a,b=world[cam][ka],world[cam][kb];v=b-a;n=np.array([-v[1],v[0]])/np.linalg.norm(v)
  row={'surface':{'surface_id':cam+'_'+str(j),'start':a.tolist(),'end':b.tolist(),'inward_normal':n.tolist(),'height_m':None,'position_sigma_m':.5,'kind':'wall'},'enabled':True}
  pieces=cut_goal_opening(row,posts,cfg['goals'][gi]['opening_margin_m']) if j==1 else [row]
  segments.extend([(np.array(x['surface']['start']),np.array(x['surface']['end'])) for x in pieces])
# Refit long wall ground traces from their original explicit mark membership.
for side in cfg['surfaces']:
 if not side['surface']['surface_id'].startswith('side_'):continue
 pts=np.array([world[x['camera_id']][x['id']] for x in side['marks'] if x['id'] in world[x['camera_id']]])
 center=pts.mean(0);_,_,vv=np.linalg.svd(pts-center);v=vv[0];t=(pts-center)@v;segments.append((center+t.min()*v,center+t.max()*v))
edges=[((40,40),(1800,40)),((1800,40),(1800,972)),((1800,972),(40,972)),((40,972),(40,40)),((920,40),(920,972)),((40,272),(308,272)),((308,272),(308,740)),((308,740),(40,740)),((1800,272),(1532,272)),((1532,272),(1532,740)),((1532,740),(1800,740))]
fig=plt.figure(figsize=(16,10));ax=fig.add_subplot(111,projection='3d');ax.set_facecolor('#e8eee7')
from scipy.interpolate import PchipInterpolator
chains=[['1','14','15'],['11','12','25'],['1','2','7','10','6','11'],['15','16','24','21','20','25'],['14','13','12'],['2','3'],['3','4','5'],['5','6'],['16','17'],['17','18','19'],['19','20']]
field_lines=[]
for chain in chains:
 ids=[k for k in chain if k in field_xyz]
 if len(ids)<2:continue
 q=np.array([field_xyz[k] for k in ids]);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];curve=PchipInterpolator(t,q,axis=0);samples=curve(np.unique(np.r_[np.linspace(0,t[-1],200),t]));field_lines.append(dict(ids=ids,xyz=samples.tolist()));ax.plot(*samples.T,color='darkgreen',lw=2)
 for k in ids:
  v=field_xyz[k];ax.scatter(*v,s=6,color='darkgreen');ax.text(v[0],v[1],.08,k,fontsize=6)
report['field_lines_xyz']=field_lines
for a,b in segments:ax.plot([a[0],b[0]],[a[1],b[1]],[0,0],color='#1976b9',lw=3)
for cam,keys in [('cam1',['P06','P29','P07','P08']),('cam2',['P14','P16','P17','P15'])]:
 for k in keys:
  q=world[cam][k];ax.scatter(q[0],q[1],0,color='#1976b9',s=18);ax.text(q[0],q[1],.12,cam+' '+k,fontsize=7)
for gi,col in [(0,'crimson'),(1,'green')]:
 gg=cfg['goals'][gi];q=np.array([goals[k] for k in gg['lower_ids']+gg['upper_ids']])
 for pair in [[0,2],[1,3],[2,3]]:ax.plot(*q[pair].T,color=col,lw=3)
 ax.plot(q[:2,0],q[:2,1],[0,0],':',color=col)
ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.set_zlabel('Z (m)');ax.set_zlim(0,4);ax.set_box_aspect((46,28,8));ax.view_init(32,-58);ax.set_title('Updated field lines + marked wall ground traces + estimated goals')
fig.text(.08,.025,'Dark: field lines | Blue: wall ground traces (height unknown) | Orange: extended blind field corners. Preview; not verified.',fontsize=10);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'field_walls_3d.png',dpi=160);ax.view_init(90,-90);fig.savefig(out/'field_walls_top.png',dpi=160)
report['goals_xyz']={k:v.tolist() for k,v in goals.items()};report['wall_segments']=[[a.tolist(),b.tolist()] for a,b in segments];report['legacy_preview_notes']=['Field geometry uses existing 42 x 23.3m metric template, not measured from pixels.','New boundary marks ray-projected under the shared pose; their metric locations are estimates.','Wall height is not measured; no vertical wall faces invented.','Blind field corners completed using planar field edge extension; not collision walls.','Camera pose and homography are fitted approximations; inspect residuals before production.']
report['notes']=['Geometry derived under shared camera poses; all control-point residuals retained.','This replaces template-only line rendering, not a validated production calibration.','Metric scale and camera pose still depend on the original field template.','No camera-independent warp is used to force inconsistent observations to match.'];(out/'geometry.json').write_text(json.dumps(report,indent=2));(out/'field_annotations_snapshot.json').write_bytes((f/'annotations.json').read_bytes());(out/'wall_annotations_snapshot.json').write_bytes((wf/'annotations.json').read_bytes());print(out);print({c:v['pose_mean_residual_px'] for c,v in report['cameras'].items()})

for cam,m in g.models.items():
 im=cv2.imread(str(f/(cam+'.jpg')));rv,tv=poses[cam]
 for line in field_lines:
  xyz=np.array(line['xyz']);uv=cv2.projectPoints(xyz,rv,tv,m.K,m.dist)[0].reshape(-1,2)
  for a,b in zip(uv[:-1],uv[1:]):
   if np.isfinite([a,b]).all() and np.abs([a,b]).max()<100000:cv2.line(im,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(0,220,255),3,cv2.LINE_AA)
 for point in d['cameras'][cam]['points']:
  k=point['id'];a=np.array([point['x'],point['y']]);aa=tuple(np.rint(a).astype(int));cv2.circle(im,aa,7,(0,255,0),2)
  if k in field_xyz:
   b=cv2.projectPoints(field_xyz[k].reshape(1,3),rv,tv,m.K,m.dist)[0].ravel();bb=tuple(np.rint(b).astype(int));cv2.drawMarker(im,bb,(0,0,255),cv2.MARKER_TILTED_CROSS,12,2);cv2.line(im,aa,bb,(255,0,255),1);cv2.putText(im,k+':'+str(round(np.linalg.norm(a-b),1)),(aa[0]+9,aa[1]-9),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
 cv2.imwrite(str(out/(cam+'_reprojection.jpg')),im)
print('Maximum shared-point residual px:',max(v for rr in field_residuals.values() for v in rr.values()))
