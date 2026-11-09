"""Observed-only maps and bounded piecewise-affine inter-camera transfer. No extrapolation."""
from pathlib import Path
import json,hashlib,copy
import cv2,numpy as np
from scipy.spatial import Delaunay
R=Path(__file__).resolve().parents[2];SRC=R/'outputs/maps/point_authority_undistorted_v1';OUT=R/'outputs/maps/cross_camera_observed_v2';OUT.mkdir(parents=True,exist_ok=True)
original=(SRC/'maps.json').read_bytes();g=json.loads(original)
for key,path in [('field',R/'tools/homography_annotation/annotations.json'),('wall',R/'tools/wall_annotation/wall_sides_cut_firstframe/annotations.json')]:
 if hashlib.sha256(path.read_bytes()).hexdigest()!=g[key+'_annotations_sha256']:raise RuntimeError('Input changed; rebuild observed point maps before transfer')
# Only known ground correspondences. Wall P IDs are camera-local, never matched by name.
lookups={cam:{p['id']:np.array(p['undistorted_xy'],float) for p in rec['maps']['field']['points'] if p['id'] not in ['8','9','22','23','30','31','32','33','40','41','42','43']} for cam,rec in g['cameras'].items()}
common=sorted(set(lookups['cam1'])&set(lookups['cam2']),key=int)
# Optional explicit human-confirmed wall correspondences, never inferred from numbering.
matchfile=Path(__file__).with_name('cross_camera_wall_correspondences.json');wallmatches=json.loads(matchfile.read_text()) if matchfile.exists() else []
if not isinstance(wallmatches,list):raise ValueError('Wall matches must be a list')
walllookups={c:{p['id']:np.array(p['undistorted_xy']) for p in v['maps']['walls']['points']} for c,v in g['cameras'].items()}
anchors={c:[lookups[c][k] for k in common] for c in lookups};anchor_labels=[{'cam1':k,'cam2':k,'kind':'field'} for k in common]
for pair in wallmatches:
 if not pair.get('confirmed'):raise ValueError('Every wall correspondence needs confirmed=true')
 for c in anchors:anchors[c].append(walllookups[c][pair[c]])
 anchor_labels.append({'cam1':pair['cam1'],'cam2':pair['cam2'],'kind':'wall'})
anchors={c:np.array(v,float) for c,v in anchors.items()}
result={'schema':'cross_camera_observed_maps_v2','coordinate_space':'per_camera_undistorted_image_pixels','homography_used':False,'pose_used':False,'metric_template_used':False,'line_extrapolation_enabled':False,'cross_camera_extrapolation_enabled':False,'source_maps_sha256':hashlib.sha256(original).hexdigest(),'anchors':anchor_labels,'wall_correspondence_file':str(matchfile.relative_to(R)),'cameras':{},'status':'bounded_transfer_only; missing wall anchor correspondences must be reviewed','notes':['Interpolated cross-camera coordinates are estimates, not additional observations.','Outside the anchor convex hull no destination coordinates are generated.','Source geometry is retained even when target projection is unavailable.','Existing camera-local points are never overwritten or snapped.','Shared field point IDs are explicitly known; wall P IDs are not globally shared.','Piecewise-affine mapping models only ground-plane correspondence; not airborne ball depth.']}
for target,source in [('cam1','cam2'),('cam2','cam1')]:
 obs=copy.deepcopy(g['cameras'][target]);
 for mm in obs['maps'].values():
  mm['lines']=[line for line in mm['lines'] if not line['inferred']];mm['blind_corner_xy']=None;mm['blind_completion_status']='no_extrapolation; use cross-camera observed references';mm.pop('blind_ray_parameters',None)
 tri=Delaunay(anchors[source]);target_verts=anchors[target];transfers=[];unsupported=[];orientation=[]
 for simplex in tri.simplices:
  a=anchors[source][simplex];b=target_verts[simplex];orientation.append(np.linalg.det(np.array([b[1]-b[0],b[2]-b[0]]))/np.linalg.det(np.array([a[1]-a[0],a[2]-a[0]])))
 sign=np.sign(np.median(orientation));valid_triangle=np.array([np.isfinite(x) and abs(x)>1e-8 and np.sign(x)==sign for x in orientation])
 for layer in ['field','walls']:
  for line in g['cameras'][source]['maps'][layer]['lines']:
   if line['inferred']:continue
   pts=np.array(line['undistorted_xy']);simplex=tri.find_simplex(pts,tol=1e-10);ok=simplex>=0;ok[ok]&=valid_triangle[simplex[ok]];mapped=np.full_like(pts,np.nan)
   ii=np.where(ok)[0]
   if len(ii):
    ss=simplex[ii];delta=pts[ii]-tri.transform[ss,2];bary=np.einsum('nij,nj->ni',tri.transform[ss,:2],delta);weights=np.c_[bary,1-bary.sum(1)];mapped[ii]=np.einsum('ni,nij->nj',weights,target_verts[tri.simplices[ss]])
   # Split at unsupported stretches. Never connect across an unknown gap.
   breaks=np.where(np.diff(np.r_[False,ok,False]))[0];parts=[]
   for a,b in zip(breaks[::2],breaks[1::2]):
    if b-a>=2:parts.append({'source_xy':pts[a:b].tolist(),'target_xy':mapped[a:b].tolist(),'sample_range':[int(a),int(b)]})
   transfers.append({'layer':layer,'name':line['name'],'source_camera':source,'control_ids':line['control_ids'],'source_observed_xy':line['undistorted_xy'],'supported_parts':parts,'supported_samples':int(ok.sum()),'total_samples':len(pts),'is_cross_camera_estimate':True})
   if not ok.all():unsupported.append({'layer':layer,'name':line['name'],'outside_or_invalid_samples':int((~ok).sum()),'total_samples':len(pts)})
 # Exact interpolation check at the mapping anchors, not a physical calibration accuracy claim.
 ss=tri.find_simplex(anchors[source],tol=1e-9);delta=anchors[source]-tri.transform[ss,2];bary=np.einsum('nij,nj->ni',tri.transform[ss,:2],delta);back=np.einsum('ni,nij->nj',np.c_[bary,1-bary.sum(1)],target_verts[tri.simplices[ss]])
 err=float(np.linalg.norm(back-anchors[target],axis=1).max())
 if err>1e-6:raise ValueError('Anchor mismatch')
 result['cameras'][target]={'observed':obs,'cross_camera_source':source,'transfers':transfers,'unsupported':unsupported,'anchor_interpolation_max_error_px':err,'invalid_triangle_count':int((~valid_triangle).sum()),'invalid_triangles':[[anchor_labels[int(i)] for i in simplex] for simplex,valid in zip(tri.simplices,valid_triangle) if not valid]}
 # Draw only observed local lines and in-support transferred segments; zero forward extensions.
 image=cv2.imread(str(R/'tools/homography_annotation'/(target+'.jpg')));h,w=image.shape[:2];K=np.array(obs['K']);D=np.array(obs['dist']);KN=np.array(obs['undistorted_K']);corrected=cv2.undistort(image,K,D,None,KN)
 allxy=np.concatenate([np.array(l['undistorted_xy']) for m in obs['maps'].values() for l in m['lines']]);lo=np.floor(np.minimum([0,0],allxy.min(0))-25).astype(int);hi=np.ceil(np.maximum([w,h],allxy.max(0))+25).astype(int);off=-lo;canvas=np.full((hi[1]-lo[1],hi[0]-lo[0],3),22,np.uint8);canvas[off[1]:off[1]+h,off[0]:off[0]+w]=corrected
 def draw(points,color,width):
  xy=np.rint(np.array(points)+off).astype(np.int32);cv2.polylines(canvas,[xy],False,color,width,cv2.LINE_AA)
 for transfer in transfers:
  for part in transfer['supported_parts']:draw(part['target_xy'],(255,200,80),2)
 for layer,color in [('field',(0,220,255)),('walls',(105,70,210))]:
  for line in obs['maps'][layer]['lines']:draw(line['undistorted_xy'],color,3)
 cv2.imwrite(str(OUT/(target+'_cross_reference.jpg')),canvas)
result['field_annotations_sha256']=g['field_annotations_sha256'];result['wall_annotations_sha256']=g['wall_annotations_sha256'];(OUT/'maps.json').write_text(json.dumps(result,indent=2));(OUT/'observed_source_snapshot.json').write_bytes(original)
summary={c:{'anchor_count':len(anchor_labels),'invalid_triangles':v['invalid_triangle_count'],'mapped_samples':sum(x['supported_samples'] for x in v['transfers']),'unmapped_samples':sum(x['total_samples']-x['supported_samples'] for x in v['transfers']),'missing_wall_matches':len(wallmatches)==0} for c,v in result['cameras'].items()}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print(OUT)
