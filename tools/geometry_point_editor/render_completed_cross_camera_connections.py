"""Render explicit saved edges in undistorted pixels; never close gaps or extend lines."""
from pathlib import Path
import sys,pickle,json,hashlib
import cv2,numpy as np
from scipy.spatial import Delaunay
from scipy.interpolate import RBFInterpolator
R=Path(__file__).resolve().parents[2];F=R/'tools/homography_annotation';W=R/'tools/wall_annotation/wall_sides_cut_firstframe';OUT=R/'outputs/maps/saved_connections_completed_v4';OUT.mkdir(parents=True,exist_ok=True)
paths={'field':F/'annotations.json','walls':W/'annotations.json'};data={k:json.loads(v.read_text()) for k,v in paths.items()}
cal=R/'assets/calibration/cameras.json'
from types import SimpleNamespace
models={cam:SimpleNamespace(mtx=v['K'],dist=v['dist']) for cam,v in json.loads(cal.read_text())['cameras'].items()}
report={'independent_transfer_accuracy_validated':False,'coordinate_space':'undistorted_image_pixels','homography_used':False,'metric_template_used':False,'line_extension_used':False,'source_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},'cameras':{},'notes':['Only explicit user connections are used. No default topology or automatic gap closure.','Shared endpoints present in target camera use target observed coordinates directly; only topology is borrowed.','Missing ground endpoints are coordinate-estimated with an exact-control thin-plate spline, including outside the control hull. Elevated endpoints are never ground-warped. These estimates have not been independently validated.','Goal-to-wall links are not created unless explicitly saved.','Corrected endpoints are joined in undistorted coordinates.']}
for cam,m in models.items():
 image=cv2.imread(str(F/(cam+'.jpg')));h,w=image.shape[:2];K=np.array(m.mtx,float);D=np.array(m.dist,float);KN,roi=cv2.getOptimalNewCameraMatrix(K,D,(w,h),1,(w,h));layers={}
 for layer,d in data.items():
  rec=d['cameras'][cam];pp=rec['points'];uv=np.array([[p['x'],p['y']] for p in pp],float);u=cv2.undistortPointsIter(uv.reshape(-1,1,2),K,D,None,KN,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2);lookup={p['id']:q.tolist() for p,q in zip(pp,u)}
  edges=rec.get('connections',[]);seen=set()
  for e in edges:
   if len(e)!=2 or any(k not in lookup for k in e):raise ValueError('Bad explicit edge')
   if tuple(sorted(e)) in seen:raise ValueError('Duplicate edge')
   seen.add(tuple(sorted(e)))
  layers[layer]={'points':lookup,'edges':[{'ids':e,'xy':[lookup[k] for k in e],'origin':'local_user_connection'} for e in edges],'local_connections_count':len(edges),'unresolved_remote':[]}
 report['cameras'][cam]={'K':K.tolist(),'dist':D.tolist(),'output_K':KN.tolist(),'image_size':[w,h],'layers':layers}
for target,source in [('cam1','cam2'),('cam2','cam1')]:
 # Known ground anchors, keeping layer namespaces separate.
 A=[];B=[]
 for layer in data:
  src=report['cameras'][source]['layers'][layer]['points'];dst=report['cameras'][target]['layers'][layer]['points']
  excluded={'8','9','22','23'} if layer=='field' else {'K05','K06','K07','K08'}
  for k in sorted(set(src)&set(dst)-excluded):A.append(src[k]);B.append(dst[k])
 A=np.array(A);B=np.array(B);tri=Delaunay(A);ratios=[]
 for ix in tri.simplices:
  a=A[ix];b=B[ix];ratios.append(np.linalg.det([b[1]-b[0],b[2]-b[0]])/np.linalg.det([a[1]-a[0],a[2]-a[0]]))
 orientation=np.sign(np.median(ratios))
 # Missing target coordinates are fitted from known corresponding ground controls.
 # This extrapolates the coordinate transfer, never the observed source line.
 center=A.mean(0);scale=np.maximum(np.ptp(A,axis=0),1.);targetcenter=B.mean(0);targetscale=np.maximum(np.ptp(B,axis=0),1.)
 warp=RBFInterpolator((A-center)/scale,(B-targetcenter)/targetscale,kernel='thin_plate_spline',smoothing=0,degree=1)
 anchorerr=float(np.linalg.norm(warp((A-center)/scale)*targetscale+targetcenter-B,axis=1).max())
 if anchorerr>1e-5:raise RuntimeError('Ground controls not interpolated')
 report['cameras'][target]['transfer_model']={'method':'thin_plate_spline_coordinate_transfer','homography_used':False,'line_extension_used':False,'outside_control_hull_estimates_enabled':True,'anchor_fit_max_px':anchorerr,'anchor_count':len(A),'independent_accuracy_validated':False}
 def transfer(p):
  q=(warp((np.array(p).reshape(1,2)-center)/scale)*targetscale+targetcenter).ravel()
  if not np.isfinite(q).all():return None
  return q.tolist()
 for layer in data:
  dst=report['cameras'][target]['layers'][layer];src=report['cameras'][source]['layers'][layer];existing={tuple(sorted(e['ids'])) for e in dst['edges']}
  for e in src['edges']:
   if e['origin']!='local_user_connection':continue
   key=tuple(sorted(e['ids']))
   if key in existing:continue
   xy=[];estimated=False;reason=None
   for k,p in zip(e['ids'],e['xy']):
    if k in dst['points']:xy.append(dst['points'][k]);continue
    if (layer=='field' and k in ['8','9','22','23']) or (layer=='walls' and k in ['K05','K06','K07','K08']):reason='missing elevated endpoint cannot be ground-transferred';break
    q=transfer(p)
    if q is None:reason='nonfinite coordinate estimate';break
    estimated=True;xy.append(q)
   if reason:dst['unresolved_remote'].append({'ids':e['ids'],'source_camera':source,'reason':reason});continue
   dst['edges'].append({'ids':e['ids'],'xy':xy,'origin':'remote_ground_transfer' if estimated else 'remote_topology_local_observations','source_camera':source,'coordinate_estimate_extrapolates_controls':bool(estimated and any(int(tri.find_simplex(np.array(p)))<0 for p in e['xy']))});existing.add(key)
for cam,record in report['cameras'].items():
 image=cv2.imread(str(F/(cam+'.jpg')));K=np.array(record['K']);D=np.array(record['dist']);KN=np.array(record['output_K']);corrected=cv2.undistort(image,K,D,None,KN);h,w=image.shape[:2]
 allxy=np.concatenate([np.array(e['xy']) for layer in record['layers'].values() for e in layer['edges']]);lo=np.floor(np.minimum(allxy.min(0),[0,0])-50).astype(int);hi=np.ceil(np.maximum(allxy.max(0),[w,h])+50).astype(int);size=hi-lo;offset=-lo
 if size.max()>18000:raise RuntimeError('Unstable coordinate transfer produced an excessive canvas')
 record['render_canvas_offset_px']=offset.tolist();combined=np.full((size[1],size[0],3),24,np.uint8);combined[offset[1]:offset[1]+h,offset[0]:offset[0]+w]=corrected;base=combined.copy()
 for layer,color in [('field',(0,220,255)),('walls',(110,70,210))]:
  pure=np.zeros((size[1],size[0],4),np.uint8);overlay=base.copy();ll=record['layers'][layer]
  for edge in ll['edges']:
   xy=np.rint(np.array(edge['xy'])+offset).astype(np.int32);estimated=edge['origin']=='remote_ground_transfer';col=(255,200,70) if estimated else color
   for canvas,cc in [(overlay,col),(combined,col),(pure,(*col,255))]:
    if estimated:
     length=np.linalg.norm(xy[1]-xy[0]);direction=(xy[1]-xy[0])/max(length,1e-9)
     for start in np.arange(0,length,32):
      a=np.rint(xy[0]+start*direction).astype(int);b=np.rint(xy[0]+min(start+20,length)*direction).astype(int);cv2.line(canvas,tuple(a),tuple(b),cc,4,cv2.LINE_AA)
    else:cv2.line(canvas,tuple(xy[0]),tuple(xy[1]),cc,3,cv2.LINE_AA)
  cv2.imwrite(str(OUT/(cam+'_'+layer+'_overlay.jpg')),overlay);cv2.imwrite(str(OUT/(cam+'_'+layer+'_map.png')),pure)
  for k,q in ll['points'].items():
   pt=tuple(np.rint(np.array(q)+offset).astype(int));cv2.circle(overlay,pt,7,(0,255,0),2);cv2.putText(overlay,k,(pt[0]+8,pt[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
  cv2.imwrite(str(OUT/(cam+'_'+layer+'_numbered.jpg')),overlay)
 cv2.imwrite(str(OUT/(cam+'_combined.jpg')),combined)
summary={c:{k:{'local':v['local_connections_count'],'remote_topology':sum(e['origin']=='remote_topology_local_observations' for e in v['edges']),'remote_estimated':sum(e['origin']=='remote_ground_transfer' for e in v['edges']),'unresolved':len(v['unresolved_remote'])} for k,v in r['layers'].items()} for c,r in report['cameras'].items()}
(OUT/'maps.json').write_text(json.dumps(report,indent=2));(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
for k,path in paths.items():(OUT/(k+'_annotations_snapshot.json')).write_bytes(path.read_bytes())
print(json.dumps(summary,indent=2));print(OUT)
