"""Undistort saved camera images and marked overlays with the same lens map."""
import os,sys,json,hashlib,pickle
from pathlib import Path
import cv2,numpy as np
r=Path(__file__).resolve().parents[2];f=Path(__file__).resolve().parent
sys.path[:0]=[str(r/'src')]
from soccer_analyzer.geometry import CameraGeometry
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
base=r/'outputs/evaluation/field_marked_blind_limits_v8';out=r/'outputs/evaluation/field_undistorted_v9';out.mkdir(parents=True,exist_ok=True)
raw=(f/'annotations.json').read_bytes();assert raw==(base/'annotations_snapshot.json').read_bytes(),'Redraw latest marked lines first'
d=json.loads(raw);report={'calibration':'existing OpenCV camera matrix and distortion; not re-estimated','annotations_sha256':hashlib.sha256(raw).hexdigest(),'cameras':{}}
for cam,m in g.models.items():
 image=cv2.imread(str(f/(cam+'.jpg')));h,w=image.shape[:2]
 # alpha=1 preserves the calibrated field of view, including black border regions.
 Knew,roi=cv2.getOptimalNewCameraMatrix(m.K,m.dist,(w,h),1.,(w,h))
 mapx,mapy=cv2.initUndistortRectifyMap(m.K,m.dist,None,Knew,(w,h),cv2.CV_32FC1)
 for name,src in [('clean',image),('lines',cv2.imread(str(base/(cam+'_lines.jpg')))),('numbered',cv2.imread(str(base/(cam+'_numbered.jpg'))))]:
  if src is None or src.shape!=image.shape:raise RuntimeError('Image dimensions mismatch')
  corrected=cv2.remap(src,mapx,mapy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  cv2.imwrite(str(out/(cam+'_'+name+'.jpg')),corrected)
 pts=d['cameras'][cam]['points'];xy=np.array([[p['x'],p['y']] for p in pts],float)
 und=cv2.undistortPointsIter(xy.reshape(-1,1,2),m.K,m.dist,None,Knew,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2)
 rays=np.c_[und,np.ones(len(und))]@np.linalg.inv(Knew).T
 back=cv2.projectPoints(rays,np.zeros(3),np.zeros(3),m.K,m.dist)[0].reshape(-1,2)
 report['cameras'][cam]={'image_size':[w,h],'K':m.K.tolist(),'dist':m.dist.tolist(),'output_K':Knew.tolist(),'valid_roi':list(map(int,roi)),'roundtrip_max_px':float(np.linalg.norm(back-xy,axis=1).max()),'points':[dict(id=p['id'],x=float(q[0]),y=float(q[1])) for p,q in zip(pts,und)]}
 print(cam,'roundtrip max px:',report['cameras'][cam]['roundtrip_max_px'])
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'annotations_snapshot.json').write_bytes(raw)
print(out)
