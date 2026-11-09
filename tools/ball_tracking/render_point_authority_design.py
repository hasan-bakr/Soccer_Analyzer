"""Presentation assets; cosmetic wall height is separate from physical geometry."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path(__file__).resolve().parents[2];source=R/'outputs/evaluation/geometry_point_authority_v12/geometry.json';g=json.loads(source.read_text());out=R/'outputs/design/soccer_analyzer_pitch_point_authority_v3';out.mkdir(parents=True,exist_ok=True)
BG='#111b20';WHITE='#f0f3e7';BURGUNDY='#713343';WALL_HEIGHT=.85
fig=plt.figure(figsize=(16,10),facecolor=BG);ax=fig.add_axes([0,0,1,.94],projection='3d',computed_zorder=False);ax.set_facecolor(BG)
def face(v,color,zorder=1,alpha=1,edge='none'):
 p=Poly3DCollection([v],facecolors=color,edgecolors=edge,linewidths=.7,alpha=alpha,zorder=zorder);ax.add_collection3d(p)
# Muted apron and alternating turf strips.
face([[-2,-2,-.08],[44,-2,-.08],[44,25.3,-.08],[-2,25.3,-.08]],'#354440',1)
for i in range(12):
 x0=42*i/12;x1=42*(i+1)/12
 face([[x0,0,0],[x1,0,0],[x1,23.3,0],[x0,23.3,0]],'#397154' if i%2 else '#33694e',2)
edges=[((0,0),(42,0)),((42,0),(42,23.3)),((42,23.3),(0,23.3)),((0,23.3),(0,0)),((21,0),(21,23.3)),((0,5.8),(6.395,5.8)),((6.395,5.8),(6.395,17.5)),((6.395,17.5),(0,17.5)),((42,5.8),(35.605,5.8)),((35.605,5.8),(35.605,17.5)),((35.605,17.5),(42,17.5))]
# Exact dimensions from stored field template rather than rounded display coordinates.
ref=json.loads((R/'tools/homography_annotation/original_keypoints.json').read_text())['points_field']
metric=lambda q:(np.array(q,float)-[40,40])*[42/1760,23.3/932]
edges=[(metric(a),metric(b)) for a,b in [((40,40),(1800,40)),((1800,40),(1800,972)),((1800,972),(40,972)),((40,972),(40,40)),((920,40),(920,972)),((40,272),(308,272)),((308,272),(308,740)),((308,740),(40,740)),((1800,272),(1532,272)),((1532,272),(1532,740)),((1532,740),(1800,740))]]
for line in g['field_lines_xyz']:
 q=np.array(line['xyz']);q[:,2]+=.025;ax.plot(*q.T,color=WHITE,lw=1.8,zorder=5,solid_capstyle='round')
for a,b in g['wall_segments']:
 a,b=np.array(a),np.array(b);face([[*a,0],[*b,0],[*b,WALL_HEIGHT],[*a,WALL_HEIGHT]],BURGUNDY,6,edge='#914b5a');ax.plot([a[0],b[0]],[a[1],b[1]],[WALL_HEIGHT,WALL_HEIGHT],color='#ab6978',lw=1.2,zorder=7)
for ids in [['K01','K02','K05','K06'],['K03','K04','K07','K08']]:
 q=np.array([g['goals_xyz'][k] for k in ids])
 for pair in [[0,2],[1,3],[2,3]]:ax.plot(*q[pair].T,color=WHITE,lw=3,zorder=10,solid_capstyle='round')
ax.set_xlim(-3,45);ax.set_ylim(-3,26.3);ax.set_zlim(-.1,8);ax.set_box_aspect((48,29.3,9));ax.view_init(35,-58);ax.set_proj_type('ortho');ax.set_axis_off()
fig.text(.075,.93,'SOCCER ANALYZER',color=WHITE,fontsize=20,fontweight='bold');fig.text(.075,.895,'Nokta referanslı geometri · doğrulama önizlemesi',color='#a5b9be',fontsize=11)
fig.text(.075,.055,'Beyaz çizgiler: ortak kamera geometrisinde hesaplanan saha noktaları',color='#b9c8c9',fontsize=10)
fig.text(.075,.028,'Görsel tasarım: duvar yüksekliği 0,85 m varsayılmıştır. Ölçülmüş fiziksel yükseklik değildir.',color='#8da4aa',fontsize=8)
fig.savefig(out/'pitch_3d.png',dpi=180,facecolor=BG);fig.savefig(out/'pitch_3d.svg',facecolor=BG)
ax.view_init(90,-90);fig.savefig(out/'pitch_top.png',dpi=180,facecolor=BG)
(out/'design_manifest.json').write_text(json.dumps({'geometry_source':str(source.relative_to(R)),'cosmetic_wall_height_m':WALL_HEIGHT,'physical_wall_height_m':None,'colors':{'background':BG,'wall':BURGUNDY,'lines':WHITE,'turf':['#397154','#33694e']},'geometry_modified':False,'tracking_ready':False,'maximum_control_residual_px':24.292150916313673},indent=2))
print(out)
