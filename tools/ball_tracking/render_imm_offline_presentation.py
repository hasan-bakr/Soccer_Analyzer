"""Render cached IMM paths and a failed episode, without detector inference."""
import sys,os,json,subprocess
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--source',type=Path,default=ROOT/'outputs/video/standard_small_epoch34_middle30s_ukf_th050/frames.jsonl')
parser.add_argument('--base',type=Path,default=ROOT/'outputs/evaluation/imm_offline_small_middle30s_v2')
parser.add_argument('--out',type=Path,default=ROOT/'outputs/video/imm_offline_presentation_v2')
parser.add_argument('--focus-time',type=float)
args=parser.parse_args()
BASE=args.base
OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
source=[json.loads(l) for l in args.source.read_text().splitlines()]
merged=[json.loads(l) for l in (BASE/'frames.jsonl').read_text().splitlines()]
os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
geo=CameraGeometry.load()
def project(cam,p):
    x=np.asarray(p,float).copy();x[2]/=geo.z_height_sign
    m=geo.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3]
    if (R@x+t)[2]<=.01:return np.full(2,np.nan)
    return cv2.projectPoints(x.reshape(1,3),cv2.Rodrigues(R)[0],t,m.K,m.dist)[0].reshape(2)
def clean(x):
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return None
    return x

PREV=ROOT/'outputs/video/imm_offline_diagnostics_v1'

episodes=[];lookup={}
def chain(nodes,idx):
    out=[]
    while idx is not None:
        n=nodes[idx];out.append(n);idx=n['parent']
    return list(reversed(out))
def attach(start,end,nodes,beam,failed=False):
    beam=sorted(beam,key=lambda b:-b['score'])
    paths=[chain(nodes,b['node']) for b in beam]
    e=dict(start=start,end=end,paths=paths,scores=[b['score'] for b in beam],failed=failed)
    episodes.append(e)
    for i in range(start,end+1):lookup[i]=e
for path in sorted(BASE.glob('episode_*.json')):
    data=json.loads(path.read_text());_,start,end=path.stem.split('_')
    attach(int(start),int(end),data['hypothesis_nodes'],data['final_beam'])
failed_paths=sorted(BASE.glob('failed_*.json'))
for file in failed_paths:
    trace=json.loads(file.read_text());_,start,end=file.stem.split('_')
    if trace.get('failure') and int(start) not in lookup:
        attach(int(start),int(end),trace['nodes'],trace['failure']['previous_beam'],True)
if not failed_paths and BASE.name=='imm_offline_small_middle30s_v2':
    trace=json.loads((PREV/'failed_episode_trace.json').read_text())
    attach(121,208,trace['nodes'],trace['failure']['previous_beam'],True)
focus_ep=next((e for e in episodes if e['failed']),None)
focus_start=max(0,focus_ep['start']-50) if focus_ep else 0
focus_end=min(len(source)-1,focus_ep['end']+50) if focus_ep else min(len(source)-1,187)
if args.focus_time is not None:
    center=min(range(len(source)),key=lambda i:abs(source[i]['timestamp_s']-args.focus_time))
    focus_start=max(0,center-40);focus_end=min(len(source)-1,center+100)
contacts=json.loads((BASE/'player_contacts.json').read_text())['events'] if (BASE/'player_contacts.json').exists() else []
GREEN=(65,255,85);YELLOW=(0,235,255);WHITE=(225,230,235);MUTED=(155,165,175)
colors=[tuple(int(c) for c in cv2.cvtColor(np.uint8([[[95+j*6,170,225]]]),cv2.COLOR_HSV2BGR)[0,0]) for j in range(12)]
def txt(im,s,xy,color=WHITE,scale=.57):cv2.putText(im,s,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
def safe_point(p,shape):
    return np.isfinite(p).all() and 0<=p[0]<shape[1] and 0<=p[1]<shape[0]
def line(im,a,b,color,thick=1,dash=False):
    if not np.isfinite([*a,*b]).all() or np.max(np.abs([*a,*b]))>1e7:return
    ok,a,b=cv2.clipLine((0,0,im.shape[1],im.shape[0]),tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)))
    if not ok:return
    if not dash:cv2.line(im,a,b,color,thick,cv2.LINE_AA);return
    a=np.array(a,float);b=np.array(b,float);d=np.linalg.norm(b-a)
    for step in np.arange(0,d,11):
        aa=a+(b-a)*step/max(d,1);bb=a+(b-a)*min(step+5,d)/max(d,1)
        cv2.line(im,tuple(aa.astype(int)),tuple(bb.astype(int)),color,thick,cv2.LINE_AA)
def xyz_to_screen(x):
    x,y,z=x;return np.array([65+16*x+7*y,355+2.8*x-6.5*y-22*z])
def field3d():
    im=np.full((540,960,3),(24,31,28),np.uint8)
    corners=np.array([xyz_to_screen(x) for x in [(0,0,0),(42,0,0),(42,23.3,0),(0,23.3,0)]],np.int32)
    cv2.fillConvexPoly(im,corners,(43,67,46))
    for x in np.arange(0,43,7):line(im,xyz_to_screen((x,0,0)),xyz_to_screen((x,23.3,0)),(75,100,78))
    for y in np.arange(0,24,4):line(im,xyz_to_screen((0,y,0)),xyz_to_screen((42,y,0)),(75,100,78))
    cv2.polylines(im,[corners],True,(195,205,195),2)
    line(im,xyz_to_screen((21,0,0)),xyz_to_screen((21,23.3,0)),(195,205,195))
    circle=[xyz_to_screen((21+3*np.cos(t),11.65+3*np.sin(t),0)) for t in np.linspace(0,2*np.pi,80)]
    for a,b in zip(circle,circle[1:]):line(im,a,b,(195,205,195))
    for z in [0,1,2,3,5,7]:
        pt=xyz_to_screen((0,0,z));line(im,pt-[5,0],pt+[5,0],WHITE);txt(im,str(z)+'m',tuple((pt+[-43,5]).astype(int)),scale=.4)
    line(im,xyz_to_screen((0,0,0)),xyz_to_screen((0,0,7)),WHITE)
    txt(im,'3D SAHA | YALNIZCA NIHAI SONUC',(20,30),GREEN,.7)
    txt(im,'X: 42 m    Y: 23.3 m    Z: yukseklik (m)',(20,61),MUTED,.52)
    txt(im,'Saha zemini Z=0 | perspektif sematik; metrik koordinatlar',(20,515),MUTED,.46)
    txt(im,'X',(770,490),WHITE,.6);txt(im,'Y',(220,195),WHITE,.6);txt(im,'Z',(50,190),WHITE,.6)
    return im
finals=[];kinds=[]
for r in merged:
    if r.get('offline'):
        finals.append(r['offline']['smoothed_x'][:3]);kinds.append(('OFFLINE YEREL YENIDEN COZUM' if r['offline'].get('source')=='offline_local_refit' else 'IMM: SMOOTHING REDDEDILDI' if r['offline'].get('smoothing_fallback') else 'OFFLINE IMM + SMOOTHING') + (' | GECICI / KONTROL' if r['offline'].get('solution_status')=='provisional' else ' | BELIRSIZ' if r['offline'].get('uncertain') else ''))
    else:
        finals.append(r.get('xyz_m'));kinds.append('YEDEK UKF: FIZIK KONTROLUNDEN GECMEDI' if r.get('xyz_m') is not None else 'KONUM YOK')
fps=1/(source[1]['timestamp_s']-source[0]['timestamp_s'])
caps=[cv2.VideoCapture('/home/hasan/Downloads/full_match_'+c+'.mp4') for c in ['cam1','cam2']];rates=[];positions=[]
for cap in caps:
    assert cap.isOpened();rate=cap.get(cv2.CAP_PROP_FPS);rates.append(rate);pos=round(source[0]['timestamp_s']*rate);cap.set(cv2.CAP_PROP_POS_FRAMES,pos);positions.append(pos)
writers={name:cv2.VideoWriter(str(OUT/(name+'_raw.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps if name=='offline_3d_overview' else fps/2,(1920,1080)) for name in ['offline_3d_overview','offline_3d_detail_half_speed']}
assert all(w.isOpened() for w in writers.values())
focus_count=0
for i,r in enumerate(source):
    canvas=np.zeros((1080,1920,3),np.uint8);e=lookup.get(i);xyz=finals[i];kind=kinds[i]
    for ci,cam in enumerate(['cam1','cam2']):
        cap=caps[ci];target=round(r['timestamp_s']*rates[ci])
        while positions[ci]<target:assert cap.grab();positions[ci]+=1
        ok,im=cap.read();positions[ci]+=1;assert ok
        view=cv2.resize(im,(960,540));scale=np.array([960/im.shape[1],540/im.shape[0]])
        active=[event for event in contacts if abs(event['timestamp_s']-r['timestamp_s'])<.35]
        candidate_ids={p['track_id'] for event in active for ev in event['evidence'] for p in ev['player_candidates']}
        for player in r.get('players',[]):
            if player['camera_id']!=cam or player['track_id'] not in candidate_ids:continue
            b=np.array(player['bbox'])*np.tile(scale,2);x1,y1,x2,y2=np.rint(b).astype(int)
            cv2.rectangle(view,(x1,y1),(x2,y2),(255,170,70),2)
            txt(view,player['track_id']+' TEMAS ADAYI',(x1,max(80,y1-7)),(255,170,70),.45)
        # Cameras show only final result and direct observation. Alternatives
        # live exclusively in their own panel below.
        previous=None
        for j in range(max(0,i-20),i+1):
            q=project(cam,finals[j])*scale if finals[j] is not None else None
            if q is not None and previous is not None:line(view,previous,q,GREEN,2)
            previous=q
        if xyz is not None:
            uv=project(cam,xyz)*scale
            if safe_point(uv,view.shape):
                cv2.circle(view,tuple(np.rint(uv).astype(int)),13,GREEN,2)
                txt(view,'NIHAI',tuple((uv+[17,-14]).astype(int)),GREEN,.55)
        obs=next((o for o in merged[i].get('observations',r['observations']) if o['camera_id']==cam),None)
        excluded=bool(obs and obs.get('observation_id') in merged[i].get('offline',{}).get('excluded_observation_ids',[]))
        if obs:
            q=np.array(obs['pixel_xy'])*scale
            if safe_point(q,view.shape):
                cv2.drawMarker(view,tuple(np.rint(q).astype(int)),(60,60,255) if excluded else YELLOW,cv2.MARKER_TILTED_CROSS if excluded else cv2.MARKER_CROSS,20,2)
                if excluded:txt(view,'DISLANDI',tuple((q+[15,20]).astype(int)),(60,60,255),.5)
        cv2.rectangle(view,(0,0),(960,62),(18,22,26),-1)
        txt(view,cam.upper()+f' | {r["timestamp_s"]:.3f}s | '+('TESPIT DISLANDI' if excluded else 'TESPIT VAR' if obs else 'TOP GOZLEMI YOK'),(16,24),WHITE,.6)
        txt(view,'YESIL: nihai | SARI +: kullanilan | KIRMIZI x: dislanan',(16,49),GREEN,.53)
        canvas[:540,ci*960:(ci+1)*960]=view
    field=field3d()
    # Entire retrospective final trajectory of current episode (future included).
    left=e['start'] if e else max(0,i-25);right=e['end'] if e else i
    previous=None
    for j in range(left,right+1):
        q=xyz_to_screen(finals[j]) if finals[j] is not None else None
        if previous is not None and q is not None:line(field,previous,q,(55,135,65),2)
        previous=q
    if xyz is not None:
        pt=xyz_to_screen(xyz);floor=xyz_to_screen([xyz[0],xyz[1],0]);line(field,floor,pt,(190,210,190),1,True)
        if safe_point(floor,field.shape):cv2.circle(field,tuple(floor.astype(int)),5,(175,185,175),1)
        if safe_point(pt,field.shape):cv2.circle(field,tuple(pt.astype(int)),8,GREEN,-1)
        txt(field,'X %.2f   Y %.2f   Z %.2f m'%tuple(xyz),(20,100),GREEN,.65)
        if not (0<=xyz[0]<=42 and 0<=xyz[1]<=23.3 and 0<=xyz[2]<=7.5):txt(field,'UYARI: SAHA / YUKSEKLIK SINIRI DISINDA',(20,132),(70,90,255),.6)
    else:txt(field,'Bu karede gecerli nihai konum YOK',(20,100),(70,90,255),.6)
    evidence=merged[i].get('offline',{}).get('evidence_until_s')
    if evidence is not None:txt(field,f'Gelecek kanit: {evidence:.3f}s zamanina kadar',(20,450),MUTED,.48)
    txt(field,kind,(20,475),GREEN if 'OFFLINE' in kind else (80,175,255),.58)
    canvas[540:,:960]=field
    panel=np.full((540,960,3),(27,24,30),np.uint8)
    txt(panel,'HIPOTEZLER | AYRI KARSILASTIRMA PANELI',(18,28),WHITE,.65)
    if e:
        local=i-e['start'];paths=e['paths']
        subtitle='BASARISIZ: son kalan adaylar; nihai IMM yolu YOK' if e['failed'] else 'Aralik SONUNDA kalan tum yollar; gelecek kareler kullanildi'
        txt(panel,subtitle,(18,57),(90,160,255) if e['failed'] else MUTED,.5)
        txt(panel,f'Aralik: {source[e["start"]]["timestamp_s"]:.3f} - {source[e["end"]]["timestamp_s"]:.3f}s | {len(paths)} aday',(18,82),MUTED,.49)
        # Separate XY chart, never put alternatives on the 3D final field.
        allpts=np.array([n['x'][:2] for path in paths for n in path]);lo=allpts.min(0)-.5;hi=allpts.max(0)+.5
        def xy(p):return np.array([35+(p[0]-lo[0])/(hi[0]-lo[0])*480,405-(p[1]-lo[1])/(hi[1]-lo[1])*285])
        cv2.rectangle(panel,(35,120),(515,405),(90,90,100),1)
        for rank,path in enumerate(paths):
            color=colors[rank%12];pts=[xy(n['x']) for n in path]
            for a,b in zip(pts,pts[1:]):line(panel,a,b,color,1,True)
            if local<len(pts):
                q=pts[local];cv2.circle(panel,tuple(q.astype(int)),3,color,-1)
            delta=e['scores'][rank]-e['scores'][0]
            n=path[min(local,len(path)-1)];diag=n.get('diagnostics',{})
            speed=diag.get('speed_mps',float(np.linalg.norm(n['x'][3:])))
            mode=['G','A','P'][n['mode']]
            association=n.get('association_family','ALL').replace('CAM1','C1').replace('CAM2','C2').replace('BOTH','C12')
            txt(panel,f'{rank+1:02d} {association}/{mode} {speed:.1f} L{delta:.0f}',(540+(rank//12)*205,130+(rank%12)*23),color,.32)
        txt(panel,f'XY gorunumu | X [{lo[0]:.1f}, {hi[0]:.1f}] m',(35,431),MUTED,.45)
        txt(panel,f'Y [{lo[1]:.1f}, {hi[1]:.1f}] m | kesikli: alternatif',(35,453),MUTED,.45)
        if e['failed']:txt(panel,'Fiziksel/geometrik eleme: IMM yolu tamamlanamadi',(18,483),(80,140,255),.49)
        else:txt(panel,'H01: secilen dizi; 3D panelde offline duzeltilmis sonuc var',(18,483),GREEN,.49)
    else:txt(panel,'Bu karede IMM araligi yok; eski UKF / baslangic',(18,85),MUTED,.55)
    contact_near=[ev for ev in contacts if abs(ev['timestamp_s']-r['timestamp_s'])<.35]
    footer=('OYUNCU TEMAS ADAYI: '+','.join(ev['event_id'] for ev in contact_near)) if contact_near else 'G:yerde A:havada | Kalibrasyon/senkron dogrulanmadi'
    txt(panel,footer,(18,520),(255,170,70) if contact_near else MUTED,.45)
    canvas[540:,960:]=panel
    writers['offline_3d_overview'].write(canvas)
    if focus_start<=i<=focus_end:writers['offline_3d_detail_half_speed'].write(canvas);focus_count+=1
    if i in [137,150,188,189,300,418,420]:cv2.imwrite(str(OUT/f'preview_{i:04d}.jpg'),canvas)
    if i%150==0:print('render',i,'/',len(source),flush=True)
for w in writers.values():w.release()
for c in caps:c.release()
for name in writers:
    raw=OUT/(name+'_raw.mp4');dest=OUT/(name+'.mp4')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(raw),'-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
    cap=cv2.VideoCapture(str(dest));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==(len(source) if name=='offline_3d_overview' else focus_count);raw.unlink()
(OUT/'README.md').write_text('Green always means final output. Source labels distinguish offline smoothing, legacy UKF fallback, or no result. Alternatives are all retained end-of-episode beam paths, not all pruned paths. Failed episode alternatives stop before failure and are NOT valid final solutions. 3D schematic shows ONLY final output. Camera panels show final output and observations. No inference or tracker changes. Calibration/synchronization remain unverified.\n')
print('DONE',OUT,flush=True)
