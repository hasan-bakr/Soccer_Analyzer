"""Draw saved raw-image ground marks, without a homography or lens transform."""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/evaluation/field_marked_blind_limits_v8'
CHAINS={
 'sideline_y40':['1','14','15'],
 'sideline_y972':['11','12','25'],
 'endline_x40':['1','2','7','10','6','11'],
 'endline_x1800':['15','16','24','21','20','25'],
 'halfway':['14','13','12'],
 'penalty_left_top':['2','3'],
 'penalty_left_front':['3','4','5'],
 'penalty_left_bottom':['5','6'],
 'penalty_right_top':['16','17'],
 'penalty_right_front':['17','18','19'],
 'penalty_right_bottom':['19','20'],
}
raw=(SOURCE/'annotations.json').read_bytes();data=json.loads(raw);OUT.mkdir(parents=True,exist_ok=True)
report={'source_sha256':hashlib.sha256(raw).hexdigest(),'method':'PCHIP through raw image marks; chord-length parameter; no homography, no undistortion, no extrapolation','excluded_goal_upper_ids':['8','9','22','23'],'cameras':{}}
for cam,record in data['cameras'].items():
 image=cv2.imread(str(SOURCE/(cam+'.jpg')))
 if image is None:raise RuntimeError('Cannot read '+cam)
 points={p['id']:np.array([p['x'],p['y']],float) for p in record['points']}
 if len(points)!=len(record['points']):raise RuntimeError('Duplicate point ID')
 rows=[];used=set();drawn=image.copy()
 camera_chains=dict(CHAINS)
 if cam=='cam1':
  camera_chains['sideline_y972']=['11','12','40','41','42']
  camera_chains['endline_x1800']=['15','16','24','21','20','43']
 else:
  camera_chains['sideline_y40']=['32','31','30','14','15']
  camera_chains['endline_x40']=['33','2','7','10','6','11']
 for name,ids in camera_chains.items():
  available=[k for k in ids if k in points]
  if len(available)<2:
   rows.append({'chain':name,'ids':available,'skipped':True});continue
  xy=np.array([points[k] for k in available]);t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
  if np.any(np.diff(t)<=0):raise RuntimeError('Coincident marks in '+name)
  curve=PchipInterpolator(t,xy,axis=0);error=float(np.max(np.linalg.norm(curve(t)-xy,axis=1)))
  if error>1e-8:raise RuntimeError('Interpolation misses a mark')
  # Include every knot explicitly, including intermediate marks.
  ts=np.unique(np.r_[np.linspace(0,t[-1],max(2,int(t[-1]/2))),t]);sample=curve(ts)
  cv2.polylines(drawn,[np.rint(sample).astype(np.int32)],False,(0,220,255),3,cv2.LINE_AA)
  used.update(available);rows.append({'chain':name,'ids':available,'missing_ids':[k for k in ids if k not in points],'max_knot_error_px':error})
 cv2.imwrite(str(OUT/(cam+'_lines.jpg')),drawn)
 for k in sorted(used,key=int):
  q=tuple(np.rint(points[k]).astype(int));cv2.circle(drawn,q,8,(0,255,0),2,cv2.LINE_AA);cv2.putText(drawn,k,(q[0]+12,q[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,0),2,cv2.LINE_AA)
 cv2.imwrite(str(OUT/(cam+'_numbered.jpg')),drawn)
 report['cameras'][cam]={'image_size':[image.shape[1],image.shape[0]],'chains':rows,'used_ground_ids':sorted(used,key=int)}
(OUT/'annotations_snapshot.json').write_bytes(raw)
(OUT/'report.json').write_text(json.dumps(report,indent=2))
print(OUT)
print('All drawn chains pass through their saved marks within 1e-8 px (before raster rounding).')
