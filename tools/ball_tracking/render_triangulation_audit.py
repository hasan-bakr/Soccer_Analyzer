"""Compare current2D fusion with gated stereoXYZ on all jointly detected frames."""
import sys,os,json,csv,math,argparse,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
import cv2,numpy as np
from soccer_analyzer.geometry import CameraGeometry
parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'outputs/integration/fusion_01_120s_140s');parser.add_argument('--undistort-iterations',type=int,default=5);parser.add_argument('--clamp-negative-height',action='store_true');parser.add_argument('--refine-reprojection',action='store_true');parser.add_argument('--max-reprojection-px',type=float,default=30.);parser.add_argument('--birdseye-reference',type=Path);args=parser.parse_args();assert args.max_reprojection_px>0;assert args.undistort_iterations>0
SOURCE=args.input;OUT=SOURCE/('triangulation' if args.undistort_iterations==5 else f'triangulation_iter{args.undistort_iterations}');OUT=OUT.with_name(OUT.name+'_groundclamp') if args.clamp_negative_height else OUT;OUT=OUT.with_name(OUT.name+'_refined') if args.refine_reprojection else OUT;OUT=OUT.with_name(OUT.name+f'_reproj{args.max_reprojection_px:g}') if args.max_reprojection_px!=30 else OUT;OUT=OUT.with_name(OUT.name+'_vs_kf2d') if args.birdseye_reference else OUT;OUT.mkdir(exist_ok=True)
base=json.loads((SOURCE/'config.json').read_text());os.environ['KEYPOINT_TARGET_DATE']=base['keypoint_date']
geo=CameraGeometry.load()
geo.geometry_cfg.triangulation_reproj_px=args.max_reprojection_px
# Keep calibrated camera poses and2D baseline fixed; change only stereo inverse distortion.
if args.undistort_iterations !=5:
 import types
 def undistort20(self,camera_id,xy):
  m=self.models[camera_id]
  p=np.array(xy,dtype=np.float64).reshape(1,1,2)
  uv=cv2.undistortPointsIter(p,m.K,m.dist,None,m.K,(cv2.TERM_CRITERIA_COUNT,args.undistort_iterations,0)).ravel()
  return float(uv[0]),float(uv[1])
 def triangulate20(self,cam1_xy,cam2_xy):
  coords=[]
  for cam,xy in [('cam1',cam1_xy),('cam2',cam2_xy)]:
   m=self.models[cam];p=np.array(xy,dtype=np.float64).reshape(1,1,2)
   coords.append(cv2.undistortPointsIter(p,m.K,m.dist,None,None,(cv2.TERM_CRITERIA_COUNT,args.undistort_iterations,0)).reshape(2,1))
  h=cv2.triangulatePoints(self.models['cam1'].projection_norm,self.models['cam2'].projection_norm,*coords).ravel()
  if not np.isfinite(h).all() or abs(h[3])<1e-9:return None
  return h[:3]/h[3]
 geo.undistort_image_point=types.MethodType(undistort20,geo)
 geo.triangulate_ball_point=types.MethodType(triangulate20,geo)
def load(name):return [json.loads(x) for x in (SOURCE/name).read_text().splitlines()]
a=load('cam1/raw.jsonl');b=load('cam2/raw.jsonl');fused={r['frame_idx']:r for r in load('fused.jsonl')};assert len(a)==len(b) and len(a)>0
reference_name='current2D'
if args.birdseye_reference:
 reference_rows=[json.loads(x) for x in args.birdseye_reference.read_text().splitlines()]
 assert [r['frame_idx'] for r in reference_rows]==[r['frame_idx'] for r in a]
 fused={r['frame_idx']:dict(field_xy=list(geo.world_to_field_xy(r['xy_m'])) if r['xy_m'] is not None else None) for r in reference_rows}
 reference_name='2D Kalman'


def raw_project(cam,xyz):
 m=geo.models[cam];rvec,_=cv2.Rodrigues(m.world_to_cam[:3,:3]);tvec=m.world_to_cam[:3,3]
 return cv2.projectPoints(np.array(xyz,dtype=np.float64).reshape(1,3),rvec,tvec,m.K,m.dist)[0].reshape(2)
# Check coordinate conventions using synthetic points; this is not real-world calibration accuracy.
errors=[]
for x,y,h in [(20,10,.1),(30,8,1),(10,15,2)]:
 truth=np.array([x,y,h/geo.z_height_sign]);one=raw_project('cam1',truth);two=raw_project('cam2',truth)
 xyz=geo.triangulate_ball_point(tuple(one),tuple(two));errors.append(float(np.linalg.norm(xyz-truth)))
assert max(errors)<0.01,errors  # OpenCV inverse distortion is approximate; require <1cm
rows=[];counts=Counter();points=[]
for one,two in zip(a,b):
 assert one['frame_idx']==two['frame_idx'];frame=one['frame_idx'];c1=one['ball_detection'];c2=two['ball_detection'];reason=[]
 record=dict(frame_idx=frame,source_seconds=one['source_seconds'],cam1_confidence=c1['confidence'] if c1 else None,cam2_confidence=c2['confidence'] if c2 else None,xyz_world=None,height_m=None,field_xy=None,epipolar_px=None,reprojection_max_px=None,ray_angle_degrees=None,accepted=False)
 if not c1 or not c2:reason=['no_stereo_pair']
 else:
  counts['paired_detections']+=1
  xyz=geo.triangulate_ball_point(tuple(c1['center']),tuple(c2['center']))
  if xyz is not None and np.isfinite(xyz).all():
   record['dlt_xyz_world']=xyz.tolist();record['dlt_height_m']=geo.world_z_to_height(xyz[2])
   if args.refine_reprojection:
    from scipy.optimize import least_squares
    observed=np.r_[c1['center'],c2['center']]
    def residual(x):return np.r_[raw_project('cam1',x),raw_project('cam2',x)]-observed
    before=residual(xyz);fit=least_squares(residual,xyz,max_nfev=100,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    success=bool(fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.fun).all())
    improved=success and float(fit.fun@fit.fun)<=float(before@before)+1e-8
    record['refinement']=dict(success=success,objective_nonincreasing=improved,nfev=fit.nfev,raw_pixel_sse_before=float(before@before),raw_pixel_sse_after=float(fit.fun@fit.fun))
    if improved:xyz=fit.x
    else:reason.append('refinement_failed')
  if xyz is None or not np.isfinite(xyz).all():reason=['nonfinite_triangulation']
  else:
   height=geo.world_z_to_height(xyz[2]);epi=geo.epipolar_distance(tuple(c1['center']),tuple(c2['center']));reproj=geo.triangulation_reprojection_error(tuple(c1['center']),tuple(c2['center']),xyz)
   depths={cam:float((geo.models[cam].world_to_cam@np.r_[xyz,1])[2]) for cam in ['cam1','cam2']}
   v1=xyz-geo.models['cam1'].camera_center_world;v2=xyz-geo.models['cam2'].camera_center_world;angle=float(np.degrees(np.arccos(np.clip(np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)),-1,1))))
   record.update(xyz_world=xyz.tolist(),height_m=height,field_xy=list(geo.world_to_field_xy(xyz[:2])),epipolar_px=epi,reprojection_max_px=reproj['max'],depths=depths,ray_angle_degrees=angle)
   if not geo.geometry_health.get('stereo_enabled'):reason.append('geometry_disabled')
   if not all(v>0 for v in depths.values()):reason.append('behind_camera')
   if epi>geo.geometry_cfg.epipolar_distance_px:reason.append('epipolar_gate')
   if reproj['max']>geo.geometry_cfg.triangulation_reproj_px:reason.append('reprojection_gate')
   if height<geo.geometry_cfg.min_height and not args.clamp_negative_height:reason.append('below_ground')
   if height>geo.geometry_cfg.max_height:reason.append('height_above_limit')
   record['raw_height_m']=height
   record['raw_xyz_world']=xyz.tolist()
   record['height_clamped']=bool(args.clamp_negative_height and height<0)
   if record['height_clamped']:
    constrained=xyz.copy();constrained[2]=0.
    record['xyz_world']=constrained.tolist();record['height_m']=0.
    record['display_reprojection_max_px']=geo.triangulation_reprojection_error(tuple(c1['center']),tuple(c2['center']),constrained)['max']
   else:record['display_reprojection_max_px']=reproj['max']
   record['accepted']=not reason
   counts['negative_candidates_clamped']+=record['height_clamped']
   counts['accepted_clamped']+=record['height_clamped'] and record['accepted']
 record['rejection_reasons']=reason
 counts['frames']+=1;counts['accepted']+=record['accepted']
 for why in reason:counts[why]+=1
 if record['accepted']:points.append(record)
 rows.append(record)
config=dict(birdseye_reference=str(args.birdseye_reference) if args.birdseye_reference else None,birdseye_reference_sha256=hashlib.sha256(args.birdseye_reference.read_bytes()).hexdigest() if args.birdseye_reference else None,refine_reprojection=args.refine_reprojection,solver='DLT then nonlinear raw-pixel least-squares' if args.refine_reprojection else 'DLT',clamp_negative_height=args.clamp_negative_height,gate_evaluation='raw stereo solution; clamping only removes below-ground rejection; constrained reprojection logged separately',inverse_distortion_iterations=args.undistort_iterations,source=str(SOURCE),frame_alignment_offset=0,synchronization_verified=False,confidence=.4,selection='D1 in each camera; raw observed centers; no airborne-only gate',geometry_gate=geo.geometry_health.get('stereo_enabled'),epipolar_limit_px=geo.geometry_cfg.epipolar_distance_px,reprojection_limit_px=geo.geometry_cfg.triangulation_reproj_px,height_range_m=[geo.geometry_cfg.min_height,geo.geometry_cfg.max_height],cheirality='positive depth in both cameras',smoothing=False,prediction=False,homography_fallback=False,world_z_to_height_sign=geo.z_height_sign,assumed_field_dimensions_m=[geo.field_length_m,geo.field_width_m],synthetic_roundtrip_max_error_m=max(errors),input_sha256={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in ['cam1/raw.jsonl','cam2/raw.jsonl','config.json']})
(OUT/'config.json').write_text(json.dumps(config,indent=2));(OUT/'frames.json').write_text(json.dumps(rows,indent=2))
fields=['frame_idx','source_seconds','accepted','cam1_confidence','cam2_confidence','height_m','raw_height_m','dlt_height_m','height_clamped','display_reprojection_max_px','epipolar_px','reprojection_max_px','ray_angle_degrees','xyz_world','rejection_reasons']
with (OUT/'frame_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k) for k in fields} for r in rows)
writer=cv2.VideoWriter(str(OUT/'comparison_2d_vs_3d.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(1920,1080));assert writer.isOpened()
MAGENTA=(255,60,255);GREEN=(0,255,0);GRAY=(140,140,140)
def text(im,t,x,y,color=(235,235,235),scale=.57):cv2.putText(im,t,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
def map_point(p):return int(40+(p[0]-geo.field_x_min)/(geo.field_x_max-geo.field_x_min)*880),int(610+(p[1]-geo.field_y_min)/(geo.field_y_max-geo.field_y_min)*430)
def iso(x,y,z):return int(1390+380*x/42-290*y/23.3),int(1000-90*x/42-210*y/23.3-150*z/7.5)
maxheight=max(points,key=lambda r:r['height_m']) if points else None
for one,two,r in zip(a,b,rows):
 frame=r['frame_idx'];im=np.zeros((1080,1920,3),np.uint8)
 for k,(cam,raw) in enumerate([('cam1',one),('cam2',two)]):
  preview=cv2.imread(str(SOURCE/cam/f'{frame:06d}.jpg'));assert preview is not None
  if r['accepted']:
   px=raw_project(cam,r['xyz_world'])/4
   if np.isfinite(px).all() and 0<=px[0]<960 and 0<=px[1]<540:
    pos=tuple(np.rint(px).astype(int));cv2.drawMarker(preview,pos,MAGENTA,cv2.MARKER_CROSS,18,2)
    obs=np.rint(np.array(raw['ball_detection']['center'])/4).astype(int);cv2.line(preview,tuple(obs),pos,MAGENTA,1)
  im[:540,k*960:(k+1)*960]=preview
 text(im,f'Lens inverse: {args.undistort_iterations} iterations | Solver: {"nonlinear" if args.refine_reprojection else "DLT"} | reproj gate={args.max_reprojection_px:g}px | SYNC UNVERIFIED',25,570,(0,210,255),.65)
 text(im,f'TOP VIEW: green={reference_name}, blue/orange=raw homography, magenta=stereo XY',25,595,scale=.58)
 cv2.rectangle(im,(40,610),(920,1040),GRAY,2);cv2.line(im,(480,610),(480,1040),GRAY,1)
 def dot(field,color,label,kind='circle'):
  if field is None:return
  x,y=map_point(field)
  if not(20<=x<=940 and 600<=y<=1060):return
  if kind=='cross':cv2.drawMarker(im,(x,y),color,cv2.MARKER_CROSS,20,2)
  else:cv2.circle(im,(x,y),7,color,2)
  text(im,label,x+10,y,color,.5)
 for raw,col,name in [(one,(255,170,40),'C1'),(two,(0,150,255),'C2')]:dot(raw['ball_detection']['field_xy'] if raw['ball_detection'] else None,col,name)
 current=fused.get(frame,{});dot(current.get('field_xy'),GREEN,'2D')
 if r['accepted']:dot(r['field_xy'],MAGENTA,'3D XY','cross')
 text(im,f't={r["source_seconds"]:.3f}s | frame={frame}',970,595,scale=.7)
 status='ACCEPTED STEREO' if r['accepted'] else 'NO ACCEPTED3D: '+','.join(r['rejection_reasons'])
 text(im,status+(' [Z CLAMPED TO GROUND]' if r.get('height_clamped') else ''),970,625,MAGENTA if r['accepted'] else (0,170,255),.48)
 if r['xyz_world'] is not None:
  x,y,z=r['xyz_world'];text(im,f'candidate X={x:.2f} Y={y:.2f} height={r["height_m"]:.3f}m rawH={r.get("raw_height_m",r["height_m"]):.3f}m',970,653,scale=.6)
  text(im,f'epi={r["epipolar_px"]:.1f}px reprojMax={r["reprojection_max_px"]:.1f}px',970,679,scale=.57)
 else:text(im,'Only raw stereo measurement; no hold/prediction/fallback',970,653,scale=.57)
 # Isometric view uses height, not raw world-Z sign.
 corners=[iso(0,0,0),iso(42,0,0),iso(42,23.3,0),iso(0,23.3,0)]
 for j in range(4):cv2.line(im,corners[j],corners[(j+1)%4],GRAY,2)
 cv2.line(im,iso(21,0,0),iso(21,23.3,0),GRAY,1)
 text(im,'3D VIEW: same XY court, vertical height',1120,720,scale=.55)
 if r['accepted']:
  x,y,_=r['xyz_world'];foot=iso(x,y,0);ball=iso(x,y,r['height_m'])
  cv2.line(im,foot,ball,MAGENTA,2);cv2.circle(im,foot,5,GRAY,1);cv2.circle(im,ball,9,MAGENTA,-1);text(im,f'{r["height_m"]:.2f}m',ball[0]+12,ball[1],MAGENTA,.6)
 text(im,'Meters depend on calibration + court42x23.3m; no position GT',970,1065,scale=.52)
 writer.write(im)
 if frame in (3350,3397) or frame-a[0]['frame_idx'] in [len(a)//4,len(a)//2,3*len(a)//4] or (maxheight and frame==maxheight['frame_idx']):cv2.imwrite(str(OUT/f'preview_{frame}.jpg'),im)
writer.release()
cap=cv2.VideoCapture(str(OUT/'comparison_2d_vs_3d.mp4'));decoded=0
while cap.read()[0]:decoded+=1
cap.release();assert decoded==len(rows)
summary=dict(reprojection_limit_px=args.max_reprojection_px,refine_reprojection=args.refine_reprojection,clamp_negative_height=args.clamp_negative_height,inverse_distortion_iterations=args.undistort_iterations,counts=counts,video_frames_verified=decoded,accepted_height_m=dict(min=min((r['height_m'] for r in points),default=None),median=float(np.median([r['height_m'] for r in points])) if points else None,max=max((r['height_m'] for r in points),default=None)),max_height_frame=maxheight['frame_idx'] if maxheight else None,synchronization_verified=False)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
(OUT/'REPORT.md').write_text(f'# Stereo triangulation drawing experiment — {args.undistort_iterations} inverse-distortion iterations\n\nAll frames with both raw Small D1 detections are triangulated, whether grounded or airborne. No interpolation or homography fallback is drawn as3D. Magenta on top views: stereo reprojected to each camera; magenta on the court: stereo XY, and in the isometric view: XY plus height. Green is {reference_name} for comparison. Missing and rejected stereo frames are marked explicitly.\n\n'+json.dumps(summary,indent=2)+f'\n\nSame {base["start"]:g}–{base["start"]+base["duration"]:g}s clip and cached detections. Calibration date2026-05-18; offset0, true synchronization unverified. Gates: geometry enabled, both camera depths positive, epipolar<=120px, max reprojection<={args.max_reprojection_px:g}px, physical height0..7.5m. Negative-height policy is recorded in config.json; with ground clamping, raw XYZ and height remain logged. Geometric gates use the raw stereo solution, and constrained reprojection error is separately recorded. Rejection reason counts may overlap. Synthetic forward/triangulation roundtrip checks coordinate conventions, not real calibration accuracy. No temporal gate or smoothing: jitter remains visible. Optional nonlinear refinement minimizes summed squared raw distorted-pixel reprojection residuals in both cameras; the solver is recorded in config.json. Negative height is clamped only after solving when requested; raw solution and DLT seed remain recorded. Absolute XYZ accuracy cannot be established without synchronized verified observations and metric GT. Production fusion logic was not changed.\n')
print(json.dumps(summary,indent=2));print(OUT)
