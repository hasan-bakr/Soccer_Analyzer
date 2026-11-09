"""Presentation assets; cosmetic wall height is separate from physical geometry."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path(__file__).resolve().parents[2];source=R/'outputs/evaluation/field_walls_cameras_blind_v11/geometry.json';g=json.loads(source.read_text());out=R/'outputs/design/soccer_analyzer_pitch_v2';out.mkdir(parents=True,exist_ok=True)
BG='#111b20';WHITE='#f0f3e7';BURGUNDY='#713343';WALL_HEIGHT=5.0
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
for a,b in edges:ax.plot([a[0],b[0]],[a[1],b[1]],[.025,.025],color=WHITE,lw=1.8,zorder=5,solid_capstyle='round')
# Join fitted boundary lines at their intersections; cosmetic enclosure only.
segments=[np.array(v,float) for v in g['wall_segments']]
long=sorted([q for q in segments if np.linalg.norm(q[1]-q[0])>30],key=lambda q:q[:,1].mean())
end=[q for q in segments if np.linalg.norm(q[1]-q[0])<=30]
def fit(q):
 pts=np.concatenate(q);c=pts.mean(0);v=np.linalg.svd(pts-c)[2][0];return c,v
lines={'low_y':fit([long[0]]),'high_y':fit([long[-1]]),'low_x':fit([q for q in end if q[:,0].mean()<21]),'high_x':fit([q for q in end if q[:,0].mean()>=21])}
def intersect(ka,kb):
 a,u=lines[ka];b,v=lines[kb];t=np.linalg.solve(np.column_stack([u,-v]),b-a)[0];return a+t*u
corners=np.array([intersect('low_x','low_y'),intersect('high_x','low_y'),intersect('high_x','high_y'),intersect('low_x','high_y')])
# This view looks from +X/-Y: hide near X-high and Y-low walls and their nets.
for a,b,label in [(corners[3],corners[2],'far_side'),(corners[0],corners[3],'far_end')]:
 if label=='far_end':
  posts=np.array([g['goals_xyz']['K01'],g['goals_xyz']['K02']]);v=b-a;tt=sorted(np.clip(((posts[:,:2]-a)@v)/(v@v),0,1));lo,hi=tt;top=max(g['goals_xyz']['K05'][2],g['goals_xyz']['K06'][2])
  for t0,t1 in [(0,lo),(hi,1)]:
   aa=a+t0*v;bb=a+t1*v;face([[*aa,0],[*bb,0],[*bb,WALL_HEIGHT],[*aa,WALL_HEIGHT]],BURGUNDY,3,edge='#945566')
  aa=a+lo*v;bb=a+hi*v;face([[*aa,top],[*bb,top],[*bb,WALL_HEIGHT],[*aa,WALL_HEIGHT]],BURGUNDY,3,edge='#945566')
 else:face([[*a,0],[*b,0],[*b,WALL_HEIGHT],[*a,WALL_HEIGHT]],BURGUNDY,3,edge='#945566')
 ax.plot([a[0],b[0]],[a[1],b[1]],[WALL_HEIGHT,WALL_HEIGHT],color='#b78690',lw=1,zorder=4)
 length=np.linalg.norm(b-a)
 for t in np.linspace(0,1,max(2,int(length/.65)+1)):
  q=a+t*(b-a);ax.plot([q[0],q[0]],[q[1],q[1]],[0,WALL_HEIGHT],color='#d5bdc0',alpha=.16,lw=.4,zorder=4)
 for z in np.arange(.65,WALL_HEIGHT,.65):ax.plot([a[0],b[0]],[a[1],b[1]],[z,z],color='#d5bdc0',alpha=.16,lw=.4,zorder=4)
# Overhead ball-stop net: no opaque roof; near side mesh omitted for visibility.
for t in np.linspace(0,1,47):
 a=corners[0]*(1-t)+corners[1]*t;b=corners[3]*(1-t)+corners[2]*t
 ax.plot([a[0],b[0]],[a[1],b[1]],[WALL_HEIGHT,WALL_HEIGHT],color='#b3c6c2',alpha=.11,lw=.35,zorder=13)
for t in np.linspace(0,1,29):
 a=corners[0]*(1-t)+corners[3]*t;b=corners[1]*(1-t)+corners[2]*t
 ax.plot([a[0],b[0]],[a[1],b[1]],[WALL_HEIGHT,WALL_HEIGHT],color='#b3c6c2',alpha=.11,lw=.35,zorder=13)
for ids in [['K01','K02','K05','K06'],['K03','K04','K07','K08']]:
 q=np.array([g['goals_xyz'][k] for k in ids])
 for pair in [[0,2],[1,3],[2,3]]:ax.plot(*q[pair].T,color=WHITE,lw=3,zorder=10,solid_capstyle='round')
for cam,v in g['blind_visualization'].items():
 c=np.array(v['camera_xyz_m']);ground=np.array(v['ground_polygon_m']);ground[:,2]=.045
 face(ground,'#ed7778',8,.12)
 for i in range(3):face([c,ground[i],ground[(i+1)%3]],'#e98a90',8,.035)
 for end in ground:ax.plot([c[0],end[0]],[c[1],end[1]],[c[2],end[2]],color='#e5a1a5',alpha=.45,lw=.75,ls='--',zorder=9)
 fw=np.array([21,11.65,c[2]])-c;fw/=np.linalg.norm(fw);side=np.cross(fw,[0,0,1]);up=np.array([0,0,1]);verts=np.array([c+a*.4*fw+b*.25*side+k*.22*up for a,b,k in [(-1,-1,-1),(-1,1,-1),(-1,1,1),(-1,-1,1),(1,-1,-1),(1,1,-1),(1,1,1),(1,-1,1)]])
 for ix in [[0,1,2,3],[4,5,6,7],[0,4,7,3],[1,5,6,2],[0,1,5,4],[3,2,6,7]]:face(verts[ix],'#d6dfe2',11,edge='#8da3af')
 lens=c+.55*fw;ax.scatter(*lens,color='#72c4d4',s=18,zorder=12,depthshade=False);ax.text(c[0],c[1],c[2]+.6,cam.upper(),color='#d6e3e8',fontsize=9,zorder=12)
ax.set_xlim(-3,45);ax.set_ylim(-3,26.3);ax.set_zlim(-.1,8);ax.set_box_aspect((48,29.3,9));ax.view_init(35,-58);ax.set_proj_type('ortho');ax.set_axis_off()
fig.text(.075,.93,'SOCCER ANALYZER',color=WHITE,fontsize=20,fontweight='bold');fig.text(.075,.895,'Bordo çevre duvarları ve top tutucu ağ',color='#a5b9be',fontsize=11)
fig.text(.075,.055,'Bordo: duvarlar     ·     Saydam kırmızı: kör bölge gösterimi',color='#b9c8c9',fontsize=10)
fig.text(.075,.028,'Yaklaşık 5 m çevre yüksekliği · Ön iki duvar görünüm için gizli · Köşeler birleştirildi',color='#8da4aa',fontsize=8)
fig.savefig(out/'pitch_3d.png',dpi=180,facecolor=BG);fig.savefig(out/'pitch_3d.svg',facecolor=BG)
ax.view_init(90,-90);fig.savefig(out/'pitch_top.png',dpi=180,facecolor=BG)
(out/'design_manifest.json').write_text(json.dumps({'geometry_source':str(source.relative_to(R)),'cosmetic_wall_height_m':WALL_HEIGHT,'physical_wall_height_m':None,'user_approx_enclosure_height_m':5.0,'hidden_walls':['high_x','low_y'],'enclosure_corners_xy':corners.tolist(),'colors':{'background':BG,'wall':BURGUNDY,'lines':WHITE,'turf':['#397154','#33694e']},'geometry_modified':False},indent=2))
print(out)
