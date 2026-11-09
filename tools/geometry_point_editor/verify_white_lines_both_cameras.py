"""Audit white ground markings separately from goals/walls using both locked camera observations."""
from pathlib import Path
import json,hashlib,csv
import cv2,numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];SOURCE=R/'outputs/geometry/approved_lock_metric3d_opposite_reference_v2/geometry.json';model=json.loads(SOURCE.read_text());LOCK=R/model['source_lock'];manifest=json.loads((LOCK/'manifest.json').read_text())
for rel,info in manifest['files'].items():assert hashlib.sha256((LOCK/rel).read_bytes()).hexdigest()==info['sha256']
locked=json.loads((LOCK/'geometry.json').read_text());OUT=R/'outputs/geometry/white_lines_both_cameras_v3';OUT.mkdir(parents=True,exist_ok=True);upper={'8','9','22','23'};poses={c:(np.array(v['rvec']),np.array(v['tvec']),np.array(v['K_undistorted'])) for c,v in model['cameras'].items()};sign=model['height_sign']
def project(cam,xyz):
 rv,tv,K=poses[cam];q=np.array(xyz,float).copy();q[2]*=sign;return cv2.projectPoints(q.reshape(1,3),rv,tv,K,np.zeros(5))[0].ravel()
def ground(cam,p):
 rv,tv,K=poses[cam];rot=cv2.Rodrigues(rv)[0];o=-rot.T@tv;ray=rot.T@(np.linalg.inv(K)@np.r_[p,1.]);t=-o[2]/ray[2]
 if t<=0:raise RuntimeError('Ground behind camera')
 q=o+t*ray;return np.r_[q[:2],0.]
observations={};percam={};edge_sources=[]
for cam,rec in locked['cameras'].items():
 percam[cam]={};layer=rec['layers']['field']
 for k,uv in layer['points'].items():
  if k in upper:continue
  q=ground(cam,uv);percam[cam][k]=q;observations.setdefault(k,[]).append({'camera':cam,'xy':uv,'weight':1.,'observed':True})
 for e in layer['edges']:
  if e['origin'] not in ['local_user_connection','line_intersection_extension']:continue
  if any(k in upper for k in e['ids']):continue
  keys=[]
  for k,uv in zip(e['ids'],e['xy']):
   if k in layer['points']:keys.append(k);continue
   kk='25' if cam=='cam1' else '1';keys.append(kk);percam[cam][kk]=ground(cam,uv);observations.setdefault(kk,[]).append({'camera':cam,'xy':uv,'weight':.35,'observed':False})
  edge_sources.append({'a':keys[0],'b':keys[1],'camera':cam,'origin':e['origin']})
points={};audit=[]
for k,obs in observations.items():
 seed=np.mean([ground(o['camera'],o['xy'])[:2] for o in obs],axis=0)
 fun=lambda xy:np.concatenate([(project(o['camera'],np.r_[xy,0.])-o['xy'])*o['weight'] for o in obs]);opt=least_squares(fun,seed,xtol=1e-12,ftol=1e-12,gtol=1e-12);points[k]=np.r_[opt.x,0.]
 cams={o['camera'] for o in obs if o['observed']};gap=float(np.linalg.norm(percam['cam1'][k]-percam['cam2'][k])) if cams=={'cam1','cam2'} else None
 audit.append({'id':k,'xyz_m':points[k].tolist(),'two_camera_ground_disagreement_m':gap,'observations':[{**o,'joint_reprojection_error_px':float(np.linalg.norm(project(o['camera'],points[k])-o['xy']))} for o in obs]})
unique={}
for e in edge_sources:unique.setdefault(tuple(sorted([e['a'],e['b']])),e)
edges=list(unique.values());endchains=[['1','2','7','10','6','11'],['15','16','24','21','20','25']]
def closest(q,chain,lookup):
 candidates=[]
 for ka,kb in zip(chain,chain[1:]):
  if ka not in lookup or kb not in lookup:continue
  a,b=lookup[ka],lookup[kb];v=b-a;t=float(np.clip((q-a)@v/(v@v),0,1));p=a+t*v;candidates.append((float(np.linalg.norm(q-p)),p,[ka,kb]))
 if not candidates:raise RuntimeError('No matching white segment')
 return min(candidates,key=lambda x:x[0])
posts=[]
for i,k in enumerate(['K01','K02','K03','K04']):
 cam='cam1' if i<2 else 'cam2';q=np.array(model['points']['goal:'+k]);dist,foot,segment=closest(q,endchains[0 if i<2 else 1],points);localdist,localfoot,_=closest(q,endchains[0 if i<2 else 1],percam[cam]);posts.append({'id':k,'authority_camera':cam,'post_ground_xyz_m':q.tolist(),'nearest_white_xyz_m':foot.tolist(),'white_segment_ids':segment,'post_to_joint_white_cm':dist*100,'post_to_authority_camera_white_cm':localdist*100,'true_intersection':dist<1e-6})
BG='#162020';WHITE='#f1f3e8';C1='#6dcbd8';C2='#eeae72'
fig=plt.figure(figsize=(16,10),facecolor=BG);ax=fig.add_subplot(111,projection='3d',computed_zorder=False);ax.set_facecolor(BG)
for cam,col in [('cam1',C1),('cam2',C2)]:
 for e in edge_sources:
  if e['camera']!=cam:continue
  q=np.array([percam[cam][e['a']],percam[cam][e['b']]]);ax.plot(*q.T,color=col,lw=.9,alpha=.65,ls='--',zorder=3)
for e in edges:
 q=np.array([points[e['a']],points[e['b']]]);ax.plot(*q.T,color=WHITE,lw=1.8,zorder=4)
for lower,upperids in [(['K01','K02'],['K05','K06']),(['K03','K04'],['K07','K08'])]:
 q=np.array([model['points']['goal:'+k] for k in lower+upperids])
 for pair in [[0,2],[1,3],[2,3]]:ax.plot(*q[pair].T,color='#a2aaa9',lw=2,zorder=5)
for p in posts:
 a=np.array(p['post_ground_xyz_m']);b=np.array(p['nearest_white_xyz_m']);ax.scatter(*a,color='#f5ca69',s=26,zorder=7);ax.plot(*np.array([a,b]).T,color='#e87676',lw=2,zorder=6);ax.text(a[0],a[1],.1,p['id'],color='#f5ca69',fontsize=8,zorder=7)
ax.set_xlim(-1,43);ax.set_ylim(-1,24.3);ax.set_zlim(0,4);ax.set_box_aspect((44,25.3,6));ax.view_init(38,-58);ax.set_axis_off();fig.suptitle('Beyaz saha çizgileri | iki kamera referans kontrolü',color=WHITE,fontsize=17);fig.text(.08,.07,'Beyaz: ortak hesap    Mavi kesikli: Cam1    Turuncu kesikli: Cam2    Sarı: direk tabanı',color='#ccd6ce',fontsize=10);fig.text(.08,.035,'Ayrışan çizgiler ölçüm/kalibrasyon farkını gösterir. Direkler beyaz çizgiye zorla taşınmadı.',color='#afbdb8',fontsize=10);fig.tight_layout();fig.savefig(OUT/'white_lines_3d.png',dpi=170,facecolor=BG);plt.close(fig)
# Separate enlarged top views make centimetre differences visible.
fig,axes=plt.subplots(1,2,figsize=(16,8),facecolor=BG)
for gi,ax in enumerate(axes):
 ax.set_facecolor('#263f35')
 for cam,col in [('cam1',C1),('cam2',C2)]:
  for e in edge_sources:
   if e['camera']!=cam:continue
   q=np.array([percam[cam][e['a']],percam[cam][e['b']]]);ax.plot(q[:,0],q[:,1],color=col,lw=1,ls='--',alpha=.8)
 for e in edges:
  q=np.array([points[e['a']],points[e['b']]]);ax.plot(q[:,0],q[:,1],color=WHITE,lw=1.6)
 for k in endchains[gi]:
  if k in points:
   q=points[k];ax.scatter(q[0],q[1],s=12,color=WHITE);ax.annotate(k,q[:2],xytext=(5,5),textcoords='offset points',color=WHITE,fontsize=8)
 for p in posts[gi*2:gi*2+2]:
  a=np.array(p['post_ground_xyz_m']);b=np.array(p['nearest_white_xyz_m']);ax.scatter(a[0],a[1],color='#f5ca69',s=45,marker='x');ax.scatter(b[0],b[1],color='#e87676',s=22);ax.plot([a[0],b[0]],[a[1],b[1]],color='#e87676',lw=2);ax.annotate(p['id']+' | '+str(round(p['post_to_joint_white_cm'],1))+' cm',a[:2],xytext=(15,12),textcoords='offset points',color='#f5ca69',fontsize=10)
 ax.set_xlim((-1.2,7.5) if gi==0 else (34.5,43.2));ax.set_ylim(5.8,17.8);ax.set_aspect('equal');ax.tick_params(colors='#bccac1');ax.set_title('Kale '+str(gi+1)+' | direk–beyaz çizgi kontrolü',color=WHITE);ax.grid(alpha=.15)
fig.tight_layout();fig.savefig(OUT/'goal_line_post_details.png',dpi=170,facecolor=BG);plt.close(fig)
for cam,rec in locked['cameras'].items():
 image=cv2.imread(str(LOCK/'inputs'/(cam+'_source.jpg')));image=cv2.undistort(image,np.array(rec['K']),np.array(rec['dist']),None,np.array(rec['output_K']))
 for e in edges:
  uv=np.array([project(cam,points[e['a']]),project(cam,points[e['b']])]);cv2.line(image,tuple(np.rint(uv[0]).astype(int)),tuple(np.rint(uv[1]).astype(int)),(230,230,230),2,cv2.LINE_AA)
 for k,p in rec['layers']['field']['points'].items():
  if k in upper:continue
  a=tuple(np.rint(p).astype(int));b=tuple(np.rint(project(cam,points[k])).astype(int));cv2.circle(image,a,6,(0,255,0),2);cv2.drawMarker(image,b,(0,0,255),cv2.MARKER_TILTED_CROSS,11,2)
 for post in posts:
  a=tuple(np.rint(project(cam,post['post_ground_xyz_m'])).astype(int));b=tuple(np.rint(project(cam,post['nearest_white_xyz_m'])).astype(int));cv2.circle(image,a,12,(0,220,255),3);cv2.line(image,a,b,(0,0,255),3);cv2.putText(image,post['id'],(a[0]+14,a[1]-14),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,220,255),2)
 cv2.imwrite(str(OUT/(cam+'_white_reprojection.jpg')),image)
gaps=[x['two_camera_ground_disagreement_m'] for x in audit if x['two_camera_ground_disagreement_m'] is not None];report={'source_lock':str(LOCK.relative_to(R)),'source_metric_conversion':str(SOURCE.relative_to(R)),'source_files_unchanged':True,'method':'independent per-camera ground rays; joint pixel-residual fit for white points; opposite-camera-authoritative goal feet kept separate','field_points':audit,'edges':edges,'post_white_contacts':posts,'summary':{'shared_observed_points':len(gaps),'median_camera_ground_disagreement_cm':float(np.median(gaps)*100),'max_camera_ground_disagreement_cm':float(max(gaps)*100)},'verified':False,'notes':['Geometric consistency audit, not proof that calibration is correct.','Golden marker is the actual post-to-ground intersection. Red marker is the nearest white line location; if separated they are NOT a true intersection.','Goal-related elevated field connections are excluded from white ground line audit and remain preserved in the lock.','Existing metric camera conversion is reused; no source points, camera pose or locked 2D line coordinates are changed.']}
(OUT/'verification.json').write_text(json.dumps(report,indent=2));
with (OUT/'white_point_errors.csv').open('w',newline='') as fh:
 writer=csv.writer(fh);writer.writerow(['id','camera_ground_gap_cm','cam1_reprojection_px','cam2_reprojection_px']);
 for p in audit:
  errs={o['camera']:o['joint_reprojection_error_px'] for o in p['observations']};writer.writerow([p['id'],None if p['two_camera_ground_disagreement_m'] is None else p['two_camera_ground_disagreement_m']*100,errs.get('cam1'),errs.get('cam2')])
for rel,info in manifest['files'].items():assert hashlib.sha256((LOCK/rel).read_bytes()).hexdigest()==info['sha256']
print(OUT);print(json.dumps(report['summary']));print(json.dumps(posts))
