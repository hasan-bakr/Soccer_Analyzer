"""Two point-authoritative maps in undistorted image pixels. No homography or pose."""
from pathlib import Path
import sys,json,pickle,hashlib
import numpy as np,cv2
from scipy.interpolate import PchipInterpolator
R=Path(__file__).resolve().parents[2];F=Path(__file__).resolve().parent;W=R/'tools/wall_annotation/wall_sides_cut_firstframe';OUT=R/'outputs/maps/point_authority_undistorted_v1';OUT.mkdir(parents=True,exist_ok=True)
cal=R/'assets/calibration/cameras.json'
from types import SimpleNamespace
models={cam:SimpleNamespace(mtx=v['K'],dist=v['dist']) for cam,v in json.loads(cal.read_text())['cameras'].items()}
fieldraw=(F/'annotations.json').read_bytes();wallraw=(W/'annotations.json').read_bytes();field=json.loads(fieldraw);walls=json.loads(wallraw)
common={'sideline_1':['1','14','15'],'sideline_2':['11','12','25'],'endline_1':['1','2','7','10','6','11'],'endline_2':['15','16','24','21','20','25'],'halfway':['14','13','12'],'penalty_1_a':['2','3'],'penalty_1_front':['3','4','5'],'penalty_1_b':['5','6'],'penalty_2_a':['16','17'],'penalty_2_front':['17','18','19'],'penalty_2_b':['19','20']}
manifest={'schema':'point_authoritative_pixel_maps_v1','coordinate_space':'undistorted_image_pixels','homography_used':False,'pose_used':False,'metric_template_used':False,'calibration_sha256':hashlib.sha256(cal.read_bytes()).hexdigest(),'field_annotations_sha256':hashlib.sha256(fieldraw).hexdigest(),'wall_annotations_sha256':hashlib.sha256(wallraw).hexdigest(),'cameras':{},'notes':['Observed curves interpolate every saved control exactly in raw image coordinates, then all samples are lens-undistorted.','Blind extensions are line intersections in the undistorted plane; they are inferred, not observed.','No physical height, depth or metre scale is inferred.','Camera maps remain separate; no inter-camera metric registration is implied.','Wall end chains are boundary traces, not validated solid collision walls; goal openings require separate classification.']}
def curve(points,ids):
 ids=[k for k in ids if k in points]
 if len(ids)<2:return None
 xy=np.array([points[k] for k in ids]);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
 if np.any(np.diff(t)<=0):raise ValueError('Coincident consecutive points')
 fun=PchipInterpolator(t,xy,axis=0);ts=np.unique(np.r_[t,np.linspace(0,t[-1],max(2,int(t[-1]/2)))])
 assert np.max(np.linalg.norm(fun(t)-xy,axis=1))<1e-8
 return ids,fun(ts)
for cam in ['cam1','cam2']:
 c=models[cam];K=np.array(c.mtx,float);dist=np.array(c.dist,float);image=cv2.imread(str(F/(cam+'.jpg')));wallimage=cv2.imread(str(W/(cam+'.jpg')))
 if image is None or wallimage is None or image.shape!=wallimage.shape:raise ValueError('Mismatched source image geometry')
 if not np.array_equal(image,wallimage):raise ValueError('Field and wall maps must refer to the same source image')
 h,w=image.shape[:2];KN,roi=cv2.getOptimalNewCameraMatrix(K,dist,(w,h),1.,(w,h))
 def und(x):return cv2.undistortPointsIter(np.array(x,float).reshape(-1,1,2),K,dist,None,KN,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2)
 chains=dict(common)
 if cam=='cam1':
  chains['sideline_2']=['11','12','40','41','42'];chains['endline_2']=['15','16','24','21','20','43']
  wallchains={'wall_side_1':['P06','P05','P04','P03','P02','P01'],'wall_end':['P06','P29','P07','P08'],'wall_side_2':['P08','P09','P10','P11','P12']}
  fieldtails=[['41','42'],['20','43']];walltails=[['P02','P01'],['P11','P12']]
 else:
  chains['sideline_1']=['32','31','30','14','15'];chains['endline_1']=['33','2','7','10','6','11']
  wallchains={'wall_side_1':['P15','P01','P02','P03','P04','P05','P06','P30','P31'],'wall_end':['P14','P16','P17','P15'],'wall_side_2':['P14','P13','P12','P11','P10','P09']}
  fieldtails=[['31','32'],['2','33']];walltails=[['P30','P31'],['P10','P09']]
 record={'image_size':[w,h],'K':K.tolist(),'dist':dist.tolist(),'undistorted_K':KN.tolist(),'maps':{}}
 for mapname,src,cc,tails,color in [('field',field,chains,fieldtails,(0,220,255)),('walls',walls,wallchains,walltails,(90,60,170))]:
  pp=src['cameras'][cam]['points'];points={p['id']:[p['x'],p['y']] for p in pp}
  if len(points)!=len(pp):raise ValueError('Duplicate point IDs')
  ids=list(points);rawpoints=np.array([points[k] for k in ids]);up=und(rawpoints);lookup=dict(zip(ids,up));lines=[]
  for name,chain in cc.items():
   result=curve(points,chain)
   if result is None:continue
   used,sample=result;transformed=und(sample);lines.append({'name':name,'control_ids':used,'raw_xy':sample.tolist(),'undistorted_xy':transformed.tolist(),'inferred':False})
  # Use only the terminal observed interval from each side, extend rays forward.
  a,b=(lookup[k] for k in tails[0]);c0,d0=(lookup[k] for k in tails[1]);u=b-a;v=d0-c0
  M=np.column_stack([u,-v]);condition=float(np.linalg.cond(M));t,s=np.linalg.solve(M,d0-b);corner=b+t*u
  valid_extension=condition<1e6 and t>=0 and s>=0
  if not valid_extension and mapname=='field':raise ValueError('Invalid field blind extension')
  for index,start in enumerate([b,d0] if valid_extension else []):
   lines.append({'name':'blind_extension_'+str(index),'control_ids':[tails[index][-1]],'undistorted_xy':np.linspace(start,corner,100).tolist(),'inferred':True})
  rays=np.c_[up,np.ones(len(up))]@np.linalg.inv(KN).T;back=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),K,dist)[0].reshape(-1,2);roundtrip=np.linalg.norm(back-rawpoints,axis=1)
  if float(roundtrip.max())>.05:raise ValueError('Lens inversion roundtrip exceeds .05px')
  record['maps'][mapname]={'points':[dict(id=k,raw_xy=points[k],undistorted_xy=lookup[k].tolist()) for k in ids],'lines':lines,'blind_corner_xy':corner.tolist() if valid_extension else None,'blind_completion_status':'completed' if valid_extension else 'not_completed: terminal observed wall directions do not intersect forward; do not invent a corner','blind_ray_parameters':[float(t),float(s)],'max_lens_roundtrip_error_px':float(roundtrip.max()),'all_observed_controls_interpolated':True,'unused_in_boundary_traces':[k for k in ids if k not in {i for line in lines for i in line['control_ids']}] }
 # Expand canvas to retain completed blind corners, rather than clipping them at image boundary.
 allxy=np.concatenate([np.array(line['undistorted_xy']) for mm in record['maps'].values() for line in mm['lines']]);lo=np.floor(np.minimum(allxy.min(0),[0,0])-40).astype(int);hi=np.ceil(np.maximum(allxy.max(0),[w,h])+40).astype(int);size=hi-lo
 if np.max(size)>14000:raise ValueError('Unstable extrapolation: oversized canvas')
 record['canvas_origin_undistorted_xy']=lo.tolist();record['canvas_size']=size.tolist();offset=-lo
 corrected=cv2.undistort(image,K,dist,None,KN);background=np.full((size[1],size[0],3),22,np.uint8);background[offset[1]:offset[1]+h,offset[0]:offset[0]+w]=corrected
 combined=background.copy()
 for mapname,color in [('field',(0,220,255)),('walls',(105,70,210))]:
  overlay=background.copy();pure=np.zeros((size[1],size[0],4),np.uint8);mm=record['maps'][mapname]
  for line in mm['lines']:
   xy=np.rint(np.array(line['undistorted_xy'])+offset).astype(np.int32);col=(255,190,60) if line['inferred'] else color
   for canvas,ccol in [(overlay,col),(combined,col),(pure,(*col,255))]:
    if line['inferred']:
     for j in range(len(xy)-1):
      if (j//4)%2==0:cv2.line(canvas,tuple(xy[j]),tuple(xy[j+1]),ccol,3,cv2.LINE_AA)
    else:cv2.polylines(canvas,[xy],False,ccol,3,cv2.LINE_AA)
  for point in mm['points']:
   if point['id'] in mm['unused_in_boundary_traces']:continue
   xy=tuple(np.rint(np.array(point['undistorted_xy'])+offset).astype(int));cv2.circle(overlay,xy,7,(0,255,0),2);cv2.putText(overlay,point['id'],(xy[0]+9,xy[1]-9),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
  cv2.imwrite(str(OUT/(cam+'_'+mapname+'_overlay.jpg')),overlay);cv2.imwrite(str(OUT/(cam+'_'+mapname+'_map.png')),pure)
 cv2.imwrite(str(OUT/(cam+'_combined.jpg')),combined);manifest['cameras'][cam]=record
(OUT/'maps.json').write_text(json.dumps(manifest,indent=2));(OUT/'field_annotations_snapshot.json').write_bytes(fieldraw);(OUT/'wall_annotations_snapshot.json').write_bytes(wallraw);print(OUT)
for cam,v in manifest['cameras'].items():print(cam,{k:{'corner':m['blind_corner_xy'],'roundtrip':m['max_lens_roundtrip_error_px']} for k,m in v['maps'].items()})
