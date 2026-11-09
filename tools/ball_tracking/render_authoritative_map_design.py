"""Style the authoritative pixel maps without changing any geometry."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];source=R/'outputs/maps/point_authority_undistorted_v1/maps.json';raw=source.read_bytes();g=json.loads(raw);out=R/'outputs/design/point_authority_maps_v4';out.mkdir(parents=True,exist_ok=True)
manifest={'geometry_source':str(source.relative_to(R)),'geometry_sha256':hashlib.sha256(raw).hexdigest(),'geometry_transformation':'none; source pixel coordinates rendered directly; only uniform display scaling and inverted display Y','units':'undistorted image pixels','metric_or_3d_claim':False,'cameras':{}}
for cam,v in g['cameras'].items():
 field=v['maps']['field'];walls=v['maps']['walls'];boundary=[np.array(line['undistorted_xy']) for line in field['lines'] if line['name'].startswith(('sideline','endline','blind_extension'))]
 # Traverse existing boundary segments; no interpolated bridging, snapping, or new corners.
 todo=list(boundary);ring=todo.pop(0).copy()
 while todo:
  choices=[(np.linalg.norm(ring[-1]-q[0]),i,False) for i,q in enumerate(todo)]+[(np.linalg.norm(ring[-1]-q[-1]),i,True) for i,q in enumerate(todo)]
  distance,i,reverse=min(choices)
  if distance>1e-6:raise RuntimeError('Field boundary has an unconnected edge; do not invent a bridge')
  q=todo.pop(i);q=q[::-1] if reverse else q;ring=np.vstack([ring,q[1:]])
 if np.linalg.norm(ring[0]-ring[-1])>1e-6:raise RuntimeError('Field boundary is not closed')
 allxy=np.concatenate([np.array(line['undistorted_xy']) for m in v['maps'].values() for line in m['lines']]);lo=allxy.min(0);hi=allxy.max(0);span=hi-lo;pad=max(span)*.045
 fig,ax=plt.subplots(figsize=(12,11),facecolor='#111b20');ax.set_facecolor('#111b20');ax.fill(ring[:,0],ring[:,1],color='#356b50',zorder=1)
 for name,m,color,width in [('field',field,'#f1f3e9',1.7),('walls',walls,'#a54f68',3.2)]:
  for line in m['lines']:
   xy=np.array(line['undistorted_xy']);ax.plot(xy[:,0],xy[:,1],color='#92adb5' if line['inferred'] else color,lw=1.2 if line['inferred'] else width,ls=(0,(7,6)) if line['inferred'] else '-',solid_capstyle='round',zorder=3 if name=='field' else 4)
 ax.set_xlim(lo[0]-pad,hi[0]+pad);ax.set_ylim(hi[1]+pad,lo[1]-pad);ax.set_aspect('equal');ax.axis('off');fig.subplots_adjust(left=.02,right=.98,bottom=.09,top=.88)
 fig.text(.09,.94,'SOCCER ANALYZER',color='#f1f3e9',fontsize=19,fontweight='bold');fig.text(.09,.905,cam.upper()+' · Nokta referanslı saha ve duvar haritası',color='#a7bbc1',fontsize=11)
 fig.text(.09,.055,'Beyaz: saha çizgileri    Bordo: duvar sınırları    Kesikli: kör bölge uzantıları',color='#bacbce',fontsize=9)
 if walls['blind_corner_xy'] is None:fig.text(.09,.028,'Bu kamerada duvar kör köşesi tamamlanmamış; kayıtlı sınırlar olduğu gibi korunmuştur.',color='#e1b99b',fontsize=8)
 fig.savefig(out/(cam+'_map.png'),dpi=180,facecolor=fig.get_facecolor());fig.savefig(out/(cam+'_map.svg'),facecolor=fig.get_facecolor());plt.close(fig)
 # Export unchanged source geometry beside the art, so downstream use cannot silently differ.
 manifest['cameras'][cam]={'field_blind_status':field['blind_completion_status'],'wall_blind_status':walls['blind_completion_status']}
(out/'geometry_source_snapshot.json').write_bytes(raw);(out/'design_manifest.json').write_text(json.dumps(manifest,indent=2));assert source.read_bytes()==raw
print(out)
