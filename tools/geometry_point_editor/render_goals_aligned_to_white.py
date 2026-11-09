from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
R=Path(__file__).resolve().parents[2];WS=R/'outputs/geometry/white_lines_both_cameras_v3/verification.json';MS=R/'outputs/geometry/approved_lock_metric3d_opposite_reference_v2/geometry.json';wr=WS.read_bytes();mr=MS.read_bytes();w=json.loads(wr);m=json.loads(mr);LOCK=R/m['source_lock'];manifest=json.loads((LOCK/'manifest.json').read_text())
for name,info in manifest['files'].items():assert hashlib.sha256((LOCK/name).read_bytes()).hexdigest()==info['sha256']
OUT=R/'outputs/design/final_white_lines_goals_aligned_v6';OUT.mkdir(parents=True,exist_ok=True);P={p['id']:np.array(p['xyz_m']) for p in w['field_points']};Q={k:np.array(v) for k,v in m['points'].items()};wall_edges=[e for e in m['edges'] if e['layer']=='walls' and not(e['a'].startswith('goal:') or e['b'].startswith('goal:'))];height=5.;BG='#142020';INK='#f1f3e7'
# User-authorized 3D post alignment. Source lock and white line coordinates are immutable.
alignment=[]
for lower,upper,chain in [('K01','K05',['1','2','7','10','6','11']),('K02','K06',['1','2','7','10','6','11']),('K03','K07',['15','16','24','21','20','25']),('K04','K08',['15','16','24','21','20','25'])]:
 old=Q['goal:'+lower].copy();candidates=[]
 for ka,kb in zip(chain,chain[1:]):
  a,b=P[ka],P[kb];v=b-a;t=float(np.clip((old-a)@v/(v@v),0,1));q=a+t*v;candidates.append((np.linalg.norm(q-old),q,[ka,kb]))
 distance,q,segment=min(candidates,key=lambda c:c[0]);delta=q-old;upperold=Q['goal:'+upper].copy();Q['goal:'+lower]=q.copy();Q['goal:'+upper]=upperold+delta
 assert abs(Q['goal:'+lower][2])<1e-9
 assert np.allclose(Q['goal:'+upper]-Q['goal:'+lower],upperold-old,atol=1e-12,rtol=0)
 alignment.append({'lower':lower,'upper':upper,'white_segment_ids':segment,'old_lower_xyz_m':old.tolist(),'new_lower_xyz_m':q.tolist(),'translation_xyz_m':delta.tolist(),'translation_cm':float(distance*100),'method':'nearest point on white endline; identical translation applied to top of same post'})
for k,v in Q.items():
 if not k.startswith('goal:'):assert np.array_equal(v,np.array(m['points'][k]))
visible=[];hidden=[]
for e in wall_edges:
 a,b=Q[e['a']],Q[e['b']];mid=(a+b)/2;v=b-a;show=mid[1]>11.65 if abs(v[0])>=abs(v[1]) else mid[0]<21;(visible if show else hidden).append(e)
fig=plt.figure(figsize=(16,10),facecolor=BG);ax=fig.add_axes([.015,.09,.97,.79],projection='3d',computed_zorder=False);ax.set_facecolor(BG)
def face(v,col,z,alpha=1,edge='none'):ax.add_collection3d(Poly3DCollection([v],facecolors=col,edgecolors=edge,linewidths=.5,alpha=alpha,zorder=z))
ring=['1','14','15','16','24','21','20','25','12','11','6','10','7','2'];poly=np.array([P[k] for k in ring]);poly[:,2]-=.03;face(poly,'#376c50',1)
for e in w['edges']:
 q=np.array([P[e['a']],P[e['b']]]);ax.plot(*q.T,color=INK,lw=1.8,zorder=5,solid_capstyle='round')
for e in visible:
 a,b=Q[e['a']],Q[e['b']];face([a,b,b+[0,0,height],a+[0,0,height]],'#783b4b',2,edge='#9b6573');ax.plot([a[0],b[0]],[a[1],b[1]],[height,height],color='#b2848f',lw=.8,zorder=3)
 for t in np.linspace(0,1,max(2,int(np.linalg.norm(b-a)/.7)+1)):
  q=a*(1-t)+b*t;ax.plot([q[0],q[0]],[q[1],q[1]],[0,height],color='#dbc8ca',lw=.35,alpha=.17,zorder=3)
 for z in np.arange(.7,height,.7):ax.plot([a[0],b[0]],[a[1],b[1]],[z,z],color='#dbc8ca',lw=.35,alpha=.17,zorder=3)
roof=np.array([Q[k] for k in ['walls:P08','walls:P13','walls:P15','walls:P06']]);roof[:,2]=height
for t in np.linspace(0,1,49):
 a=roof[0]*(1-t)+roof[1]*t;b=roof[3]*(1-t)+roof[2]*t;ax.plot(*np.array([a,b]).T,color='#d0dcd2',alpha=.1,lw=.35,zorder=9)
for t in np.linspace(0,1,29):
 a=roof[0]*(1-t)+roof[3]*t;b=roof[1]*(1-t)+roof[2]*t;ax.plot(*np.array([a,b]).T,color='#d0dcd2',alpha=.1,lw=.35,zorder=9)
goal_edges=[e for e in m['edges'] if e['a'].startswith('goal:') or e['b'].startswith('goal:')];seen=set()
for e in goal_edges:
 kk=tuple(sorted([e['a'],e['b']]))
 if kk in seen:continue
 seen.add(kk);q=np.array([Q[e['a']],Q[e['b']]]);ax.plot(*q.T,color=INK,lw=2.5,zorder=7,solid_capstyle='round')
blind=[]
for cam,ids,corner in [('cam1',['42','43'],'25'),('cam2',['32','33'],'1')]:
 c=np.array(m['cameras'][cam]['camera_xyz_m']);ground=np.array([P[ids[0]],P[corner],P[ids[1]]]);ground[:,2]=.025;face(ground,'#e68287',6,.1)
 for i in range(3):face([c,ground[i],ground[(i+1)%3]],'#e68287',6,.025)
 for end in ground:ax.plot(*np.array([c,end]).T,color='#d5a0a3',lw=.65,alpha=.45,ls='--',zorder=7)
 blind.append({'camera':cam,'camera_xyz':c.tolist(),'ground_xyz':ground.tolist(),'visualization_only':True})
 fw=np.array([21.,11.65,c[2]])-c;fw/=np.linalg.norm(fw);side=np.cross(fw,[0,0,1]);up=np.array([0,0,1]);verts=np.array([c+a*.4*fw+b*.25*side+k*.22*up for a,b,k in [(-1,-1,-1),(-1,1,-1),(-1,1,1),(-1,-1,1),(1,-1,-1),(1,1,-1),(1,1,1),(1,-1,1)]])
 for ix in [[0,1,2,3],[4,5,6,7],[0,4,7,3],[1,5,6,2],[0,1,5,4],[3,2,6,7]]:face(verts[ix],'#d8e2e4',10,edge='#8caaad')
 ax.text(c[0],c[1],c[2]+.6,cam.upper(),color='#d7e6e4',fontsize=9,zorder=11)
ax.set_xlim(-3,45);ax.set_ylim(-3,26.3);ax.set_zlim(-.1,8);ax.set_box_aspect((48,29.3,9));ax.view_init(35,-58);ax.set_proj_type('ortho');ax.set_axis_off();fig.text(.075,.94,'SOCCER ANALYZER',color=INK,fontsize=20,fontweight='bold');fig.text(.075,.905,'İki kamera referanslı beyaz çizgiler · bordo duvarlar · beyaz çizgiye oturtulmuş direkler',color='#a7beb8',fontsize=10);fig.text(.075,.055,'Yaklaşık 5 m çevre ve üst ağ · Ön iki duvar görünüm için gizli · Kırmızı hacimler görsel kör bölge rehberi',color='#bbcfc7',fontsize=9);fig.text(.075,.03,'Direk tabanları beyaz çizgiye oturtuldu. Bu 3D düzeltme ayrı kaydedildi; kaynak noktalar korunuyor.',color='#90a9a0',fontsize=8)
fig.savefig(OUT/'final_3d.png',dpi=190,facecolor=BG);fig.savefig(OUT/'final_3d.svg',facecolor=BG);ax.view_init(90,-90);fig.savefig(OUT/'final_top.png',dpi=190,facecolor=BG);plt.close(fig)
scene={'status':'final_presentation_candidate; tracking calibration not validated','source_lock':m['source_lock'],'white_source':str(WS.relative_to(R)),'white_source_sha256':hashlib.sha256(wr).hexdigest(),'wall_goal_source':str(MS.relative_to(R)),'wall_goal_source_sha256':hashlib.sha256(mr).hexdigest(),'field_points':{k:v.tolist() for k,v in P.items()},'field_edges':w['edges'],'wall_goal_points':{k:v.tolist() for k,v in Q.items()},'goal_alignment':alignment,'wall_edges':wall_edges,'goal_edges':goal_edges,'visible_wall_edges':visible,'hidden_wall_edges':hidden,'wall_display_height_m':height,'wall_height_approximate':True,'camera_blind_displays':blind,'white_geometry_modified':False,'wall_goal_geometry_modified':True,'wall_geometry_modified':False,'goal_post_alignment_user_authorized':True,'reprojection_validation':w['summary'],'tracking_ready':False}
(OUT/'scene.json').write_text(json.dumps(scene,indent=2));(OUT/'white_verification_snapshot.json').write_bytes(wr);(OUT/'wall_goal_geometry_snapshot.json').write_bytes(mr)
assert WS.read_bytes()==wr and MS.read_bytes()==mr
for p in w['field_points']:assert scene['field_points'][p['id']]==p['xyz_m']
for name,info in manifest['files'].items():assert hashlib.sha256((LOCK/name).read_bytes()).hexdigest()==info['sha256']
(OUT/'goal_alignment.json').write_text(json.dumps(alignment,indent=2));print(json.dumps(alignment));(OUT/'README.md').write_text('Kullanıcı talebiyle K01–K04 direk tabanları en yakın beyaz kale çizgisine taşındı. İlgili üst noktalar aynı vektörle taşındı; direk vektörleri/yükseklikleri korundu. Duvarlar, beyaz çizgiler ve kilitli kaynaklar değişmedi. goal_alignment.json bütün yer değiştirmelerini metre/santimetre olarak kaydeder. Bu sahne sunum/3D hizalama sürümüdür; yeni fiziksel kalibrasyon doğrulaması değildir. Önceki kaynak geometrisi ayrıca saklandı. ' + 'Yeni beyaz çizgi koordinatları ve karşı kamera referanslı duvar/kale koordinatları değiştirilmeden birleştirildi. Kaynak SHA256 değerleri scene.json içinde. Yaklaşık 5m duvar, ağ ve kamera simgeleri görsel katmandır. Ön duvarlar yalnız görünümde gizlidir; geometride saklanır. Sunum sürümüdür: kalibrasyon farkları henüz giderilmedi, takip için doğrulanmadı. Kilitli iki kamera kayıtları değişmedi.')
print(OUT);print('White points unchanged:',len(P),'edges:',len(w['edges']),'lock verified.')
