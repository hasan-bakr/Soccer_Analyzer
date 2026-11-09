"""Complete supported adjacent edges by their intersection in undistorted pixels."""
from pathlib import Path
import json,copy,hashlib
import cv2,numpy as np
R=Path(__file__).resolve().parents[2];SRC=R/'outputs/maps/saved_connections_undistorted_v3';OUT=R/'outputs/maps/line_intersection_p13_adjusted_v7';OUT.mkdir(parents=True,exist_ok=True);old=json.loads((SRC/'maps.json').read_text())
for name,p in [('field',R/'tools/homography_annotation/annotations.json'),('walls',R/'tools/wall_annotation/wall_sides_cut_firstframe/annotations.json')]:
 if hashlib.sha256(p.read_bytes()).hexdigest()!=old['source_sha256'][name]:raise RuntimeError('Saved points changed. Rebuild saved-connection local map first.')
report=copy.deepcopy(old);report['method']='Local explicit observed edges plus forward intersection of adjacent terminal line segments';report['cross_camera_coordinate_transfer_used']=False;report['notes']=['No cross-camera spline, homography, or metric template. Cam1 far wall uses user-requested local length-ratio estimate from Cam2 P12-P13.','Observed vertices unchanged.','Added corners are intersections of explicitly selected connected terminal edges in undistorted pixels.','Do not close goal-to-wall gaps. Parallel, backward or unsupported intersections are left unresolved.'];report['intersection_results']={}
for cam,record in report['cameras'].items():
 for layer in record['layers'].values():layer['edges']=[e for e in layer['edges'] if e['origin']=='local_user_connection'];layer['unresolved_remote']=[]
 record.pop('transfer_model',None)
 configs={'field':[['41','42'],['20','43']] if cam=='cam1' else [['31','32'],['2','33']], 'walls':[['P02','P01'],['P21','P20']] if cam=='cam1' else [['P60','P09'],['P30','P31']]}
 report['intersection_results'][cam]={}
 for layer,tails in configs.items():
  ll=record['layers'][layer];lookup=ll['points'];observed={tuple(sorted(e['ids'])) for e in ll['edges']}
  if layer=='walls':
   rear=['P21','P20'] if cam=='cam1' else ['P30','P31']
   if tuple(sorted(rear)) not in observed:
    ll['edges'].append({'ids':rear,'xy':[lookup[k] for k in rear],'origin':'user_authorized_goalback_boundary'});observed.add(tuple(sorted(rear)))
  if any(tuple(sorted(e)) not in observed for e in tails):raise RuntimeError('Requested terminal line is not user-connected')
  a,b=(np.array(lookup[k]) for k in tails[0]);c,d=(np.array(lookup[k]) for k in tails[1]);u=b-a;v=d-c;angle=float(np.degrees(np.arccos(np.clip(abs(u@v)/(np.linalg.norm(u)*np.linalg.norm(v)),0,1))));M=np.column_stack([u,-v]);cond=float(np.linalg.cond(M))
  if cond>1e6:report['intersection_results'][cam][layer]={'status':'no stable intersection','tails':tails};continue
  t,s=np.linalg.solve(M,d-b);corner=b+t*u;valid=t>=-1e-9 and s>=-1e-9 and angle>2
  report['intersection_results'][cam][layer]={'status':'completed' if valid else 'not completed: terminal lines are not adjacent forward edges','tails':tails,'intersection_xy':corner.tolist(),'ray_parameters':[float(t),float(s)],'acute_angle_deg':angle}
  if not valid:continue
  if np.linalg.norm(corner-(b+d)/2)>20000:raise RuntimeError('Unstable far intersection')
  for i,start in enumerate([b,d]):
   ll['edges'].append({'ids':[tails[i][-1],cam+'_'+layer+'_corner'],'xy':[start.tolist(),corner.tolist()],'origin':'line_intersection_extension'})
  # Check both added pieces terminate at the exact same intersection and lie on original lines.
  for start,vec in [(b,u),(d,v)]:
   distance=abs(np.linalg.det(np.array([vec,corner-start])))/np.linalg.norm(vec)
   if distance>1e-6:raise RuntimeError('Corner not on source line')
 # Complete the second corner where the far side wall meets the same goal-back line.
 ll=record['layers']['walls'];lookup=ll['points'];far=[['P11','P12'],['P20','P21']] if cam=='cam1' else [['P04','P05'],['P31','P30']]
 a,b=(np.array(lookup[k]) for k in far[0]);c,d=(np.array(lookup[k]) for k in far[1]);u=b-a;v=d-c;M=np.column_stack([u,-v]);t,s=np.linalg.solve(M,d-b);corner=b+t*u
 valid=t>=0 and s>=0 and np.linalg.cond(M)<1e6
 if cam=='cam1':
  other=report['cameras']['cam2']['layers']['walls']['points']
  p11,p12,p13=(np.array(other[k]) for k in ['P11','P12','P13'])
  source_interval=float(np.linalg.norm(p12-p11));source_extension=float(np.linalg.norm(p13-p12))
  if source_interval<1e-6:raise RuntimeError('Cam2 P11-P12 baseline is zero')
  target_interval=float(np.linalg.norm(b-a));local_scale=target_interval/source_interval
  corner=b+(b-a)/target_interval*(source_extension*local_scale);valid=True
  report['cam1_p13_estimate']={'source_camera':'cam2','source_ids':['P11','P12','P13'],'source_P11_P12_px':source_interval,'source_P12_P13_px':source_extension,'target_P11_P12_px':target_interval,'local_length_scale':local_scale,'target_P12_P13_px':source_extension*local_scale,'estimated_P13_xy':corner.tolist(),'method':'local adjacent-interval length ratio; extend Cam1 P11-to-P12 direction','approximate':True,'rear_wall_connection':'P21 to estimated P13','other_corners_unchanged':True}
 report['intersection_results'][cam]['walls_far']={'status':'completed' if valid else 'invalid forward intersection','method':'local_length_ratio_P13_estimate' if cam=='cam1' else 'line_intersection','tails':far,'intersection_xy':corner.tolist(),'ray_parameters':[float(t),float(s)]}
 if valid:
  for i,start in enumerate([b,d]):ll['edges'].append({'ids':[far[i][-1],cam+'_wall_far_corner'],'xy':[start.tolist(),corner.tolist()],'origin':'line_intersection_extension'})
 image=cv2.imread(str(R/'tools/homography_annotation'/(cam+'.jpg')));h,w=image.shape[:2];K=np.array(record['K']);D=np.array(record['dist']);KN=np.array(record['output_K']);image=cv2.undistort(image,K,D,None,KN)
 allxy=np.concatenate([np.array(e['xy']) for ll in record['layers'].values() for e in ll['edges']]);lo=np.floor(np.minimum(allxy.min(0),[0,0])-60).astype(int);hi=np.ceil(np.maximum(allxy.max(0),[w,h])+60).astype(int);off=-lo;size=hi-lo;base=np.full((size[1],size[0],3),22,np.uint8);base[off[1]:off[1]+h,off[0]:off[0]+w]=image;combined=base.copy()
 for layer,color in [('field',(0,220,255)),('walls',(110,70,210))]:
  canvas=base.copy();ll=record['layers'][layer]
  for e in ll['edges']:
   xy=np.array(e['xy'])+off
   for im in [canvas,combined]:
    if e['origin']=='line_intersection_extension':
     length=np.linalg.norm(xy[1]-xy[0]);direction=(xy[1]-xy[0])/max(length,1e-9)
     for t in np.arange(0,length,36):cv2.line(im,tuple(np.rint(xy[0]+t*direction).astype(int)),tuple(np.rint(xy[0]+min(t+23,length)*direction).astype(int)),(255,220,60),4,cv2.LINE_AA)
    else:cv2.line(im,tuple(np.rint(xy[0]).astype(int)),tuple(np.rint(xy[1]).astype(int)),color,3,cv2.LINE_AA)
  result=report['intersection_results'][cam][layer]
  if result['status']=='completed':
   xy=tuple(np.rint(np.array(result['intersection_xy'])+off).astype(int))
   for im in [canvas,combined]:cv2.circle(im,xy,12,(0,255,130),3);cv2.putText(im,'KOSE',(xy[0]+16,xy[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,130),2)
  if layer=='walls' and report['intersection_results'][cam]['walls_far']['status']=='completed':
   xy=tuple(np.rint(np.array(report['intersection_results'][cam]['walls_far']['intersection_xy'])+off).astype(int))
   for im in [canvas,combined]:cv2.circle(im,xy,12,(0,255,130),3);cv2.putText(im,'KOSE',(xy[0]+16,xy[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,130),2)
  cv2.imwrite(str(OUT/(cam+'_'+layer+'.jpg')),canvas)
 cv2.imwrite(str(OUT/(cam+'_combined.jpg')),combined);record['render_canvas_offset_px']=off.tolist()
(OUT/'maps.json').write_text(json.dumps(report,indent=2));print(json.dumps(report['intersection_results'],indent=2));print(OUT)
