"""Build reviewable physical walls from existing camera-local ground audit."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from soccer_analyzer.tracking.wall_geometry import build_geometry
p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,default=ROOT/'outputs/evaluation/wall_ground_audit_20261105_v1/points.json');p.add_argument('--output',type=Path,default=ROOT/'outputs/evaluation/physical_walls_v1');a=p.parse_args()
config=build_geometry(json.loads(a.audit.read_text()))
a.output.mkdir(parents=True,exist_ok=True)
(a.output/'physical_walls.json').write_text(json.dumps(config,indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(12,7))
ax.plot([0,42,42,0,0],[0,0,23.3,23.3,0],color='gray',linestyle=':',label='Playing lines (not walls)')
for row in config['surfaces']:
 s=row['surface'];x,y=zip(s['start'],s['end']);color='tab:blue' if row['enabled'] else 'tab:orange'
 ax.plot(x,y,color=color,linestyle='-' if row['enabled'] else '--',linewidth=3,label=s['surface_id']+(' / goal opening unknown' if not row['enabled'] else ' / provisional'))
 import numpy as np
 ends=np.array([s['start'],s['end']]);n=np.array(s['inward_normal']);band=np.concatenate([ends+n*s['position_sigma_m'],(ends-n*s['position_sigma_m'])[::-1]])
 ax.fill(band[:,0],band[:,1],color=color,alpha=.12)
ax.set_aspect('equal');ax.set_xlabel('X (m)');ax.set_ylabel('Y (m)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(a.output/'physical_walls.png',dpi=140)
print(json.dumps(dict(output=str(a.output),enabled=sum(r['enabled'] for r in config['surfaces']),unresolved=sum(not r['enabled'] for r in config['surfaces']))))
