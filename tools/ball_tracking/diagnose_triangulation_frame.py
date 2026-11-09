"""Numerical DLT and calibration/sensitivity audit for frame3343, no model/label edits."""
import sys,os,json
from pathlib import Path
import numpy as np,cv2
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src';sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
BASE=ROOT/'outputs/integration/fusion_01_120s_140s';OUT=BASE/'triangulation/diagnosis_3343';OUT.mkdir(exist_ok=True)
raw={cam:{r['frame_idx']:r for r in map(json.loads,(BASE/cam/'raw.jsonl').read_text().splitlines())} for cam in ['cam1','cam2']}
frame=3343;p=np.array([*raw['cam1'][frame]['ball_detection']['center'],*raw['cam2'][frame]['ball_detection']['center']])
uv=[cv2.undistortPoints(p[k*2:k*2+2].reshape(1,1,2),g.models[cam].K,g.models[cam].dist).ravel() for k,cam in enumerate(['cam1','cam2'])]
P=[g.models[cam].projection_norm for cam in ['cam1','cam2']]
A=np.vstack([uv[0][0]*P[0][2]-P[0][0],uv[0][1]*P[0][2]-P[0][1],uv[1][0]*P[1][2]-P[1][0],uv[1][1]*P[1][2]-P[1][1]])
U,S,V=np.linalg.svd(A);homogeneous=V[-1];xyz=homogeneous[:3]/homogeneous[3]
actual=g.triangulate_ball_point(tuple(p[:2]),tuple(p[2:]));assert np.allclose(xyz,actual,atol=1e-9)
def height(q):return g.world_z_to_height(g.triangulate_ball_point(tuple(q[:2]),tuple(q[2:]))[2])
def raw_project(cam,x):
 m=g.models[cam];rv,_=cv2.Rodrigues(m.world_to_cam[:3,:3]);return cv2.projectPoints(np.asarray(x).reshape(1,3),rv,m.world_to_cam[:3,3],m.K,m.dist)[0].ravel()
reprojected={cam:raw_project(cam,xyz).tolist() for cam in ['cam1','cam2']}
sensitivity=[];grad=[]
for k,name in enumerate(['cam1_u','cam1_v','cam2_u','cam2_v']):
 q=p.copy();q[k]-=1;r=p.copy();r[k]+=1;deriv=(height(r)-height(q))/2;grad.append(deriv);sensitivity.append(dict(variable=name,minus1px_height_m=height(q),plus1px_height_m=height(r),height_change_m_per_px=deriv))
grad=np.array(grad);delta=-height(p)*grad/(grad@grad)
# Distortion inversion accuracy: same K/dist, more iteration; no changes to production math.
uv_precise=[cv2.undistortPointsIter(p[k*2:k*2+2].reshape(1,1,2),g.models[cam].K,g.models[cam].dist,None,None,(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-14)).ravel() for k,cam in enumerate(['cam1','cam2'])]
Xh=cv2.triangulatePoints(P[0],P[1],uv_precise[0].reshape(2,1),uv_precise[1].reshape(2,1)).ravel();precise_xyz=Xh[:3]/Xh[3]
# Nonlinear raw-pixel least squares checks whether DLT itself causes the sign.
def residual(x):return np.r_[raw_project('cam1',x)-p[:2],raw_project('cam2',x)-p[2:]]
opt=least_squares(residual,xyz,xtol=1e-12,ftol=1e-12,gtol=1e-12)
kp=next(json.loads(x) for x in (ROOT/'assets/calibration/keypoints.jsonl').read_text().splitlines() if json.loads(x)['updated_at']=='2026-05-18')
refs=[]
for pid in sorted(set(kp['points_image_cam1']) & set(kp['points_image_cam2'])):
 one=kp['points_image_cam1'][pid];two=kp['points_image_cam2'][pid]
 if min(one+two)<0:continue
 X=g.triangulate_ball_point(tuple(one),tuple(two));expected=2.1 if pid in ['8','9','22','23'] else 0
 refs.append(dict(id=pid,expected_height_m=expected,triangulated_height_m=g.world_z_to_height(X[2]),height_residual_m=g.world_z_to_height(X[2])-expected))
sync=[]
for off in range(-10,11):
 other=raw['cam2'].get(frame+off)
 if other and other['ball_detection']:
  q=np.r_[p[:2],other['ball_detection']['center']];sync.append(dict(cam2_offset_frames=off,height_m=height(q),epipolar_px=g.epipolar_distance(tuple(q[:2]),tuple(q[2:]))))
report=dict(frame_idx=frame,raw_centers=p.tolist(),normalized_centers=[x.tolist() for x in uv],camera_models={cam:dict(K=m.K.tolist(),dist=m.dist.ravel().tolist(),P=m.projection_norm.tolist(),camera_center_world=m.camera_center_world.tolist(),pose=m.pose_diag) for cam,m in g.models.items()},DLT_A=A.tolist(),singular_values=S.tolist(),homogeneous_solution=homogeneous.tolist(),xyz_world=xyz.tolist(),height_sign=g.z_height_sign,height_m=height(p),raw_reprojected_centers=reprojected,raw_pixel_residuals=residual(xyz).tolist(),sensitivity=sensitivity,minimum_linearized_pixel_delta_for_zero_height=delta.tolist(),height_after_that_delta_m=height(p+delta),iterative_undistort_height_m=g.world_z_to_height(precise_xyz[2]),nonlinear_raw_pixel_fit_height_m=g.world_z_to_height(opt.x[2]),nonlinear_raw_pixel_fit_residuals=residual(opt.x).tolist(),reference_height_checks=refs,offset_sensitivity=sync)
(OUT/'calculation.json').write_text(json.dumps(report,indent=2))
# Source crops let a reviewer determine whether model centers really point at the same physical ball.
zooms=[]
for k,cam in enumerate(['cam1','cam2']):
 cap=cv2.VideoCapture(str(Path('/home/hasan/Downloads')/f'01_18_18052026_{cam}.mp4'))
 first=min(raw[cam]);cap.set(cv2.CAP_PROP_POS_FRAMES,first)
 for _ in range(first,frame+1):
  ok,img=cap.read();assert ok
 cap.release()
 preview=cv2.resize(img,(960,540));ball=raw[cam][frame]['ball_detection'];bx=ball['bbox'];x1,y1,x2,y2=[round(v/4) for v in bx]
 cv2.rectangle(preview,(x1,y1),(x2,y2),(0,255,0),2);cv2.putText(preview,f'ball {ball["confidence"]:.3f}',(max(0,x1-20),max(20,y1-8)),0,.6,(0,255,0),1)
 cv2.putText(preview,f'{cam} {raw[cam][frame]["source_seconds"]:.3f}s | ball=True',(15,30),0,.8,(255,255,255),2)
 _,encoded=cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,88]);assert encoded.tobytes()==(BASE/cam/f'{frame:06d}.jpg').read_bytes(), 'Decode differs from inference; do not draw cached boxes on this frame'
 bbox=raw[cam][frame]['ball_detection']['bbox'];cx,cy=p[k*2:k*2+2];side=300;x=max(0,min(img.shape[1]-side,int(cx-side/2)));y=max(0,min(img.shape[0]-side,int(cy-side/2)))
 crop=img[y:y+side,x:x+side].copy();cv2.rectangle(crop,(round(bbox[0]-x),round(bbox[1]-y)),(round(bbox[2]-x),round(bbox[3]-y)),(0,255,0),1);cv2.drawMarker(crop,(round(cx-x),round(cy-y)),(255,0,255),cv2.MARKER_CROSS,10,1);crop=cv2.resize(crop,(900,900));cv2.putText(crop,f'{cam} frame3343: center=({cx:.3f},{cy:.3f})',(12,30),0,.7,(255,255,255),2);zooms.append(crop)
cv2.imwrite(str(OUT/'source_crops.jpg'),np.hstack(zooms))
print(json.dumps({k:report[k] for k in ['raw_centers','normalized_centers','DLT_A','homogeneous_solution','xyz_world','height_sign','height_m','raw_pixel_residuals','sensitivity','iterative_undistort_height_m','nonlinear_raw_pixel_fit_height_m']},indent=2))
print('ground reference residual minmax',min(r['height_residual_m'] for r in refs if r['expected_height_m']==0),max(r['height_residual_m'] for r in refs if r['expected_height_m']==0))
print(OUT)
