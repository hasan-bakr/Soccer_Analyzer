import os,sys,json
from pathlib import Path
import cv2,numpy as np
r=Path(__file__).resolve().parents[2];sys.path[:0]=[str(r/'src')]
from soccer_analyzer.geometry import CameraGeometry
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
f=Path(__file__).resolve().parent;d=json.loads((f/'annotations.json').read_text());ref=json.loads((f/'original_keypoints.json').read_text());out=r/'outputs/evaluation/homography_direct_raw_v5';out.mkdir(parents=True,exist_ok=True);report={}
edges=[((40,40),(1800,40)),((1800,40),(1800,972)),((1800,972),(40,972)),((40,972),(40,40)),((920,40),(920,972)),((40,272),(308,272)),((308,272),(308,740)),((308,740),(40,740)),((1800,272),(1532,272)),((1532,272),(1532,740)),((1532,740),(1800,740))]
for cam,m in g.models.items():
 pts=[p for p in d['cameras'][cam]['points'] if p['id'] not in ['8','9','22','23']];raw=np.array([[p['x'],p['y']] for p in pts]);dst=np.array([ref['points_field'][p['id']] for p in pts],float)
 und=cv2.undistortPointsIter(raw.reshape(-1,1,2),m.K,m.dist,None,m.K_homography,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2);H,_=cv2.findHomography(dst,und,0)
 def project(x):
  uv=cv2.perspectiveTransform(np.array(x,float).reshape(-1,1,2),H).reshape(-1,2);rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(m.K_homography).T
  return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),m.K,m.dist)[0].reshape(-1,2)
 im=cv2.imread(str(f/(cam+'.jpg')));clean=im.copy()
 for a,b in edges:
  uv=project(np.linspace(a,b,300))
  for p,q in zip(uv[:-1],uv[1:]):
   if np.isfinite([p,q]).all() and np.abs([p,q]).max()<100000:cv2.line(im,tuple(np.int32(p)),tuple(np.int32(q)),(0,220,255),3,cv2.LINE_AA)
 cv2.imwrite(str(out/(cam+'_lines.jpg')),im);pred=project(dst);rows=[]
 for p,a,b in zip(pts,raw,pred):
  e=float(np.linalg.norm(a-b));rows.append(dict(id=p['id'],error_px=e));aa=tuple(np.int32(a));bb=tuple(np.int32(b));cv2.line(im,aa,bb,(255,0,255),2);cv2.circle(im,aa,9,(0,255,0),2);cv2.drawMarker(im,bb,(0,0,255),cv2.MARKER_TILTED_CROSS,14,2);cv2.putText(im,p['id']+':'+str(round(e,1)),(aa[0]+12,aa[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
 cv2.imwrite(str(out/(cam+'_diagnostics.jpg')),im)
 corrected=cv2.undistort(clean,m.K,m.dist,None,m.K_homography)
 for p,u in zip(pts,und):
  a=tuple(np.int32(u));cv2.circle(corrected,a,8,(0,255,0),2);cv2.putText(corrected,p['id'],a,cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
 cv2.imwrite(str(out/(cam+'_undistorted_points.jpg')),corrected);report[cam]=dict(mean_error_px=float(np.mean([x['error_px'] for x in rows])),points=rows,H_field_to_undistorted=H.tolist());print(cam,report[cam]['mean_error_px'])
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'annotations_snapshot.json').write_bytes((f/'annotations.json').read_bytes())
