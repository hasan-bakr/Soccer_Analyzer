"""Separate metric reconstruction from the approved immutable 2D lock."""
from pathlib import Path
import json,hashlib,pickle,sys
import cv2,numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path(__file__).resolve().parents[2];pointer=json.loads((R/'data/geometry_locks/LATEST_APPROVED.json').read_text());LOCK=R/pointer['approved_lock'];manifest=json.loads((LOCK/'manifest.json').read_text())
for name,info in manifest['files'].items():
 if hashlib.sha256((LOCK/name).read_bytes()).hexdigest()!=info['sha256']:raise RuntimeError('Lock integrity error: '+name)
g=json.loads((LOCK/'geometry.json').read_text());data={k:json.loads((LOCK/'inputs'/(k+'_annotations.json')).read_text()) for k in ['field','walls']};OUT=R/'outputs/geometry/approved_lock_metric3d_opposite_reference_v2';OUT.mkdir(parents=True,exist_ok=True)
# Only measured outer rectangle and halfway references constrain camera pose.
metric={'1':[0.,0.],'11':[0.,23.3],'15':[42.,0.],'25':[42.,23.3],'14':[21.,0.],'12':[21.,23.3],'13':[21.,11.65]}
poses={};camera_reports={};fieldsets={};wallsets={};rawobservations={}
for cam,rec in g['cameras'].items():
 K=np.array(rec['output_K']);f=rec['layers']['field']['points'];w=rec['layers']['walls']['points'];fieldsets[cam]=f;wallsets[cam]=w
 # The approved blind intersection is an inferred observation of the missing field corner.
 f=dict(f);missing='25' if cam=='cam1' else '1';f[missing]=g['intersection_results'][cam]['field']['intersection_xy']
 ids=list(metric);obj=np.array([[*metric[k],0.] for k in ids]);uv=np.array([f[k] for k in ids]);ok,rv,tv=cv2.solvePnP(obj,uv,K,np.zeros(5),flags=cv2.SOLVEPNP_ITERATIVE)
 if not ok:raise RuntimeError('Cannot solve camera pose')
 weights=np.array([.35 if k==missing else 1. for k in ids]);start=np.r_[rv.ravel(),tv.ravel()]
 def fun(x):return ((cv2.projectPoints(obj,x[:3],x[3:],K,np.zeros(5))[0].reshape(-1,2)-uv)*weights[:,None]).ravel()
 opt=least_squares(fun,start,max_nfev=200);rv,tv=opt.x[:3],opt.x[3:];rot=cv2.Rodrigues(rv)[0];center=-rot.T@tv;poses[cam]=(rv,tv,K);camera_reports[cam]={'rvec':rv.tolist(),'tvec':tv.tolist(),'K_undistorted':K.tolist(),'pose_control_ids':ids,'pose_control_errors_px':dict(zip(ids,np.linalg.norm(cv2.projectPoints(obj,rv,tv,K,np.zeros(5))[0].reshape(-1,2)-uv,axis=1).tolist())),'raw_center':center.tolist()}
height_sign=float(np.sign(np.median([x['raw_center'][2] for x in camera_reports.values()])))
for cam,c in camera_reports.items():c['camera_xyz_m']=[c['raw_center'][0],c['raw_center'][1],c['raw_center'][2]*height_sign]
def project(cam,q):
 rv,tv,K=poses[cam];q=np.array(q,float).copy();q[2]*=height_sign;return cv2.projectPoints(q.reshape(1,3),rv,tv,K,np.zeros(5))[0].ravel()
def ground(cam,p):
 rv,tv,K=poses[cam];rot=cv2.Rodrigues(rv)[0];o=-rot.T@tv;ray=rot.T@(np.linalg.inv(K)@np.r_[p,1.]);t=-o[2]/ray[2]
 if t<=0:raise RuntimeError('Ground ray behind camera')
 return o+t*ray
# Correspondences are explicit and layer-namespaced. Field goal points coincide with K markers.
field_goal_alias={'10':'K01','7':'K02','21':'K03','24':'K04','9':'K05','8':'K06','22':'K07','23':'K08'}
def key(layer,k):return 'goal:'+field_goal_alias[k] if layer=='field' and k in field_goal_alias else ('goal:'+k if layer=='walls' and k.startswith('K') else layer+':'+k)
obs={};local_keys={};edge_records=[]
for cam,rec in g['cameras'].items():
 for layer,ll in rec['layers'].items():
  for k,p in ll['points'].items():
   kk=key(layer,k);obs.setdefault(kk,[]).append({'camera':cam,'xy':p,'weight':1.,'source_layer':layer,'source_id':k,'observed':True});local_keys[(cam,layer,k)]=kk
  for e in ll['edges']:
   for k,p in zip(e['ids'],e['xy']):
    if (cam,layer,k) in local_keys:continue
    if layer=='field':kk='field:'+('25' if cam=='cam1' else '1')
    elif k.endswith('wall_far_corner'):kk='walls:'+('P13' if cam=='cam1' else 'P06')
    else:kk='walls:'+('P15' if cam=='cam1' else 'P08')
    local_keys[(cam,layer,k)]=kk;obs.setdefault(kk,[]).append({'camera':cam,'xy':p,'weight':.35,'observed':False,'source_id':k,'source_layer':layer})
   edge_records.append({'layer':layer,'a':local_keys[(cam,layer,e['ids'][0])],'b':local_keys[(cam,layer,e['ids'][1])],'camera':cam,'source_ids':e['ids'],'origin':e['origin']})
points={};residuals={}
for kk,observations in obs.items():
 elevated=kk.startswith('goal:') and int(kk.split(':K')[1])>=5
 if kk.startswith('field:') and kk.split(':')[1] in metric:
  xy=np.array(metric[kk.split(':')[1]]);q=np.r_[xy,0.]
 else:
  seeds=[]
  for o in observations:
   if not elevated:seeds.append(ground(o['camera'],o['xy'])[:2])
  seed=np.median(seeds,axis=0) if seeds else np.array([0. if kk in ['goal:K05','goal:K06'] else 42.,11.65])
  def residual(q):return np.concatenate([(project(o['camera'],q)-o['xy'])*o['weight'] for o in observations])
  if elevated:q=least_squares(residual,np.r_[seed,2.2],bounds=([-20,-20,.05],[62,43.3,10]),max_nfev=200).x
  else:
   opt=least_squares(lambda xy:residual(np.r_[xy,0.]),seed,max_nfev=200);q=np.r_[opt.x,0.]
 points[kk]=q.tolist();residuals[kk]=[{**o,'error_px':float(np.linalg.norm(project(o['camera'],q)-o['xy']))} for o in observations]
# User-defined authority: each goal and its rear ground references come from the opposite camera.
authority={}
def ground_display(cam,uv):
 q=ground(cam,uv);q[2]=0.;return q
def ray_display(cam,uv):
 rv,tv,K=poses[cam];rot=cv2.Rodrigues(rv)[0];o=-rot.T@tv;v=rot.T@(np.linalg.inv(K)@np.r_[uv,1.]);o[2]*=height_sign;v[2]*=height_sign;return o,v
for cam,lower,upper in [('cam1',['K01','K02'],['K05','K06']),('cam2',['K03','K04'],['K07','K08'])]:
 lookup=wallsets[cam];a,b=[ground_display(cam,lookup[k]) for k in lower];normal=np.cross(b-a,[0.,0.,1.]);normal/=np.linalg.norm(normal)
 for k,q in zip(lower,[a,b]):points['goal:'+k]=q.tolist();authority['goal:'+k]={'camera':cam,'source_id':k,'method':'observed lower-post ray intersected with common ground plane'}
 for k in upper:
  o,v=ray_display(cam,np.array(lookup[k]));den=normal@v
  if abs(den)<1e-9:raise RuntimeError('Goal top ray parallel to goal plane')
  t=normal@(a-o)/den;q=o+t*v
  if t<=0 or q[2]<=0:raise RuntimeError('Invalid authoritative goal top')
  points['goal:'+k]=q.tolist();authority['goal:'+k]={'camera':cam,'source_id':k,'method':'observed upper-post ray intersected with vertical plane through authoritative lower posts'}
# Rear ground traces remain separate from the front goal frame.
for cam,ids in [('cam1',['P06','P29','P07','P08','P30','D31']),('cam2',['P13','P16','P17','P15','P20','P21'])]:
 for k in ids:
  if k not in wallsets[cam]:continue
  kk='walls:'+k;points[kk]=ground_display(cam,wallsets[cam][k]).tolist();authority[kk]={'camera':cam,'source_id':k,'method':'opposite-camera ground ray'}
# The original far-goal rear reference pair is Cam1 P30/D31; use that pair for the rear edge.
if 'D31' in wallsets['cam1']:
 points['walls:P31']=points['walls:D31'][:];authority['walls:P31']={'camera':'cam1','source_id':'D31','method':'explicit original rear-reference pair P30/D31; P31 rear-edge coordinate uses this source'}
for kk,rr in residuals.items():
 for o in rr:
  o['error_px']=float(np.linalg.norm(project(o['camera'],points[kk])-o['xy']));o['used_as_authority']=kk in authority and o['camera']==authority[kk]['camera'] and o.get('source_layer')=='walls' and o.get('source_id')==authority[kk]['source_id']
primary_errors={kk:float(np.linalg.norm(project(v['camera'],points[kk])-wallsets[v['camera']][v['source_id']])) for kk,v in authority.items()}
if max(primary_errors.values())>1e-5:raise RuntimeError('Authoritative opposite-camera point moved')
# Merge only identical physical edges; retain every source record for audit.
unique={}
for e in edge_records:unique.setdefault((e['layer'],*sorted([e['a'],e['b']])),e)
edges=list(unique.values());report={'source_lock':str(LOCK.relative_to(R)),'source_manifest_sha256':hashlib.sha256((LOCK/'manifest.json').read_bytes()).hexdigest(),'field_dimensions_m':[42.,23.3],'dimensions_confirmed_by_user':True,'coordinate_space':'shared_metric_xyz_m','source_2d_geometry_modified':False,'method':'shared metric camera pose; opposite-camera authoritative goals and rear ground references; shared least-squares elsewhere','height_sign':height_sign,'cameras':camera_reports,'points':points,'edges':edges,'edge_sources':edge_records,'reprojection_residuals':residuals,'tracking_ready':False,'opposite_camera_authority':authority,'opposite_camera_authority_errors_px':primary_errors,'notes':['The source maps are immutable. A separate metric conversion is authorized and recorded here.','Locked 2D observations may not all fit a single rigid 3D scene; all residuals are retained, not hidden.','Inferred corner observations have weight .35; observed coordinates weight 1.','Measured rectangle and halfway positions anchor the metric coordinate system. Penalty dimensions are not forced to old template.','Wall point IDs are matched as user confirmed. Goal aliases are explicitly recorded.','Wall top height 5m is approximate user input, shown for visualization only.'] }
errors=[o['error_px'] for rr in residuals.values() for o in rr if o['observed']];report['summary']={'observed_reprojection_median_px':float(np.median(errors)),'observed_reprojection_p95_px':float(np.percentile(errors,95)),'observed_reprojection_max_px':float(max(errors))}
# Detailed 2D overlays are the acceptance check for this additional conversion.
for cam,rec in g['cameras'].items():
 im=cv2.imread(str(LOCK/'inputs'/(cam+'_source.jpg')));im=cv2.undistort(im,np.array(rec['K']),np.array(rec['dist']),None,np.array(rec['output_K']))
 for e in edges:
  uv=[project(cam,points[k]) for k in [e['a'],e['b']]]
  if np.isfinite(uv).all() and np.abs(uv).max()<100000:cv2.line(im,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[1]).astype(int)),(0,220,255) if e['layer']=='field' else (120,70,210),2,cv2.LINE_AA)
 for kk,rr in residuals.items():
  for o in rr:
   if o['camera']!=cam or not o['observed']:continue
   a=tuple(np.rint(o['xy']).astype(int));b=tuple(np.rint(project(cam,points[kk])).astype(int));cv2.circle(im,a,6,(0,255,0),2);cv2.drawMarker(im,b,(0,0,255),cv2.MARKER_TILTED_CROSS,10,2)
 cv2.imwrite(str(OUT/(cam+'_metric_reprojection.jpg')),im)
fig=plt.figure(figsize=(16,10),facecolor='#162020');ax=fig.add_subplot(111,projection='3d',computed_zorder=False);ax.set_facecolor('#162020');ax.add_collection3d(Poly3DCollection([[[0,0,-.04],[42,0,-.04],[42,23.3,-.04],[0,23.3,-.04]]],facecolors='#356b50',alpha=1,zorder=1))
for e in edges:
 q=np.array([points[e['a']],points[e['b']]]);goal=e['a'].startswith('goal:') or e['b'].startswith('goal:');col='#edf1e4' if e['layer']=='field' or goal else '#c3728c';ax.plot(*q.T,color=col,lw=1.8 if not goal else 2.4,zorder=6 if goal else 5)
for cam,c in camera_reports.items():
 q=np.array(c['camera_xyz_m']);ax.scatter(*q,s=45,color='#88c7d3',zorder=9);ax.text(*q,cam.upper(),color='#eef5ed',fontsize=10)
xy=np.array(list(points.values()));ax.set_xlim(min(-2,xy[:,0].min()),max(44,xy[:,0].max()));ax.set_ylim(min(-2,xy[:,1].min()),max(25.3,xy[:,1].max()));ax.set_zlim(0,max(7,max(x['camera_xyz_m'][2] for x in camera_reports.values())+1));ax.set_box_aspect((46,27,9));ax.view_init(35,-58);ax.set_axis_off();fig.suptitle('Soccer Analyzer | karşı kamera referanslı ortak 3D aday',color='#f1f3e9',fontsize=17);fig.text(.08,.035,'Kilitli kayıt korunmuştur. Ek dönüşüm doğrulama bekliyor; görüntü hata raporuyla birlikte incelenmeli.',color='#c9c9b9',fontsize=10);fig.tight_layout();fig.savefig(OUT/'shared_metric_3d.png',dpi=170,facecolor=fig.get_facecolor());ax.view_init(90,-90);fig.savefig(OUT/'shared_metric_top.png',dpi=170,facecolor=fig.get_facecolor())
(OUT/'geometry.json').write_text(json.dumps(report,indent=2));(OUT/'summary.json').write_text(json.dumps(report['summary'],indent=2))
for name,info in manifest['files'].items():assert hashlib.sha256((LOCK/name).read_bytes()).hexdigest()==info['sha256']
print(OUT);print(json.dumps(report['summary']))
