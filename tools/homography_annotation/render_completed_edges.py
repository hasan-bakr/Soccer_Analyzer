"""Complete only unmarked boundary tails with a lens-aware homography."""
import os,sys,json,hashlib
from pathlib import Path
import cv2,numpy as np
r=Path(__file__).resolve().parents[2];f=Path(__file__).resolve().parent
sys.path[:0]=[str(r/'src')]
from soccer_analyzer.geometry import CameraGeometry
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
g=CameraGeometry.load()
d=json.loads((f/'annotations.json').read_text());ref=json.loads((f/'original_keypoints.json').read_text())['points_field'];base=r/'outputs/evaluation/field_marked_lines_v6';out=r/'outputs/evaluation/field_completed_edges_v7';out.mkdir(parents=True,exist_ok=True)
assert (base/'annotations_snapshot.json').read_bytes()==(f/'annotations.json').read_bytes(),'Marks changed; redraw marked lines first'
chains=[['1','14','15'],['11','12','25'],['1','2','7','10','6','11'],['15','16','24','21','20','25']]
report={}
for cam,record in d['cameras'].items():
 m=g.models[cam];points={p['id']:np.array([p['x'],p['y']],float) for p in record['points']};ids=[k for k in points if k not in ['8','9','22','23']]
 raw=np.array([points[k] for k in ids]);und=cv2.undistortPointsIter(raw.reshape(-1,1,2),m.K,m.dist,None,m.K_homography,(cv2.TERM_CRITERIA_COUNT,20,0)).reshape(-1,2);field=np.array([ref[k] for k in ids],float);H,_=cv2.findHomography(field,und,0)
 def project(x):
  uv=cv2.perspectiveTransform(np.array(x,float).reshape(-1,1,2),H).reshape(-1,2);rays=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(m.K_homography).T
  return cv2.projectPoints(rays,np.zeros(3),np.zeros(3),m.K,m.dist)[0].reshape(-1,2)
 images={suffix:cv2.imread(str(base/(cam+'_'+suffix+'.jpg'))) for suffix in ['lines','numbered']};rows=[]
 for chain in chains:
  available=[i for i,k in enumerate(chain) if k in points]
  if not available:continue
  for a,b in [(0,min(available)),(max(available),len(chain)-1)]:
   if a==b:continue
   ka,kb=chain[a],chain[b];xy=np.linspace(ref[ka],ref[kb],500);uv=project(xy)
   # Keep the homography shape and attach it exactly to the nearest observed endpoint.
   anchor=ka if ka in points else kb;index=0 if anchor==ka else -1;shift=points[anchor]-uv[index];weights=np.linspace(1.,0.,len(uv)) if index==0 else np.linspace(0.,1.,len(uv));uv+=weights[:,None]*shift
   for image in images.values():
    for j in range(len(uv)-1):
     if (j//8)%2==0 and np.isfinite(uv[j:j+2]).all() and np.abs(uv[j:j+2]).max()<100000:cv2.line(image,tuple(np.rint(uv[j]).astype(int)),tuple(np.rint(uv[j+1]).astype(int)),(255,200,0),3,cv2.LINE_AA)
   rows.append(dict(from_id=ka,to_id=kb,anchor_id=anchor,alignment_translation_px=shift.tolist(),method='lens-aware homography with tapered endpoint alignment; common homography corner'))
 for suffix,image in images.items():cv2.imwrite(str(out/(cam+'_'+suffix+'.jpg')),image)
 report[cam]={'added_segments':rows,'field_to_undistorted_homography':H.tolist()}
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'annotations_snapshot.json').write_bytes((f/'annotations.json').read_bytes());print(json.dumps({c:v['added_segments'] for c,v in report.items()},indent=2))
