"""Short cached episode, shared posterior anchor, no detector inference."""
import argparse,hashlib,json,os,sys,time
from dataclasses import fields
from pathlib import Path
import numpy as np
import cv2
from replay_resources import ReplayBudget,write_json
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.ball_measurement_selection import annotate_measurements,trajectory_quality
from soccer_analyzer.tracking.player_ball_contact import annotate_contacts
from soccer_analyzer.tracking.ball_segment_recovery import reassociate_quality_windows


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--reference-run',type=Path,required=True)
    p.add_argument('--episode',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--player',action='store_true');p.add_argument('--regional-recovery',action='store_true');p.add_argument('--robust-regional-recovery',action='store_true')
    a=p.parse_args();budget=ReplayBudget().acquire()
    if a.output.exists():raise ValueError('Use a new output directory')
    ref=json.loads((a.reference_run/a.episode).read_text());anchor=ref['hypothesis_nodes'][0]
    start,end=ref['frames'][0]['timestamp_s'],ref['frames'][-1]['timestamp_s'];x,P=np.array(anchor['x']),np.array(anchor['P']);mode=OfflineBallIMM.modes[anchor['mode']]
    del anchor,ref
    os.environ['KEYPOINT_TARGET_DATE']='2026-05-18'
    geo=CameraGeometry.load()
    def project(cam,pos):
        xyz=np.asarray(pos,float).copy();xyz[2]/=geo.z_height_sign
        m=geo.models[cam];R=m.world_to_cam[:3,:3];t=m.world_to_cam[:3,3]
        if (R@xyz+t)[2]<=.01:return np.full(2,np.nan)
        return cv2.projectPoints(xyz.reshape(1,3),cv2.Rodrigues(R)[0],t,m.K,m.dist)[0].reshape(2)
    raw=[json.loads(line) for line in a.source.read_text().splitlines()]
    frames=[dict(timestamp_s=r['timestamp_s'],observations=r['observations'],players=r.get('players',[])) for r in raw]
    frames=annotate_measurements(frames,geo.models,{'cam1':(3840,2160),'cam2':(3840,2160)})
    events=annotate_contacts(frames)['events']
    for event in events:frames[event['transition_index']]['contact_event']=event
    for k in range(2,len(frames)):
        evidence=False
        for cam in {o['camera_id'] for o in frames[k]['observations']}:
            seq=[next((o for o in frames[j]['observations'] if o['camera_id']==cam),None) for j in range(k-2,k+1)]
            if any(o is None or o.get('confidence',0)<.8 for o in seq):continue
            d1=frames[k-1]['timestamp_s']-frames[k-2]['timestamp_s'];d2=frames[k]['timestamp_s']-frames[k-1]['timestamp_s']
            if not(0<d1<=.1 and 0<d2<=.1):continue
            v1=(np.asarray(seq[1]['pixel_xy'])-seq[0]['pixel_xy'])/d1;v2=(np.asarray(seq[2]['pixel_xy'])-seq[1]['pixel_xy'])/d2
            evidence |= bool(np.linalg.norm(v2-v1)>200 and max(np.linalg.norm(v1),np.linalg.norm(v2))<6000)
        frames[k]['motion_event_candidate']=evidence
    frames=[f for f in frames if start-1e-8<=f['timestamp_s']<=end+1e-8]
    allowed={f.name for f in fields(OfflineConfig)};old=json.loads((a.reference_run/'summary.json').read_text())['config']
    cfg={k:v for k,v in old.items() if k in allowed};cfg.update(player_relationship=a.player,serialize_hypotheses=False,association_imm=False)
    engine=OfflineBallIMM(project,OfflineConfig(**cfg));started=time.monotonic()
    result=engine.run(frames,x,P,mode)
    if a.regional_recovery:result['frames'],result['regional_reassociation']=reassociate_quality_windows(engine,frames,result['frames'],robust=a.robust_regional_recovery)
    result['frames']=trajectory_quality(project,frames,result['frames'],engine.config.pixel_sigma)
    rows=result['frames'];steps=[(float(np.linalg.norm(np.asarray(b['smoothed_x'])[:3]-a['smoothed_x'][:3])),b['timestamp_s']) for a,b in zip(rows,rows[1:])]
    code_paths=[Path(__file__),SRC/'soccer_analyzer/tracking/player_ball_relationship.py',SRC/'soccer_analyzer/tracking/ball_imm_offline.py',SRC/'soccer_analyzer/tracking/ball_segment_recovery.py']
    code_hashes={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in code_paths}
    report=dict(robust_regional_recovery=a.robust_regional_recovery,regional_recovery=a.regional_recovery,code_sha256=code_hashes,player_relationship=a.player,frames=len(rows),start_s=start,end_s=end,anchor_x=x.tolist(),anchor_P=P.tolist(),
        input_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),reference_episode=a.episode,
        elapsed_s=time.monotonic()-started,memory_limit_bytes=budget.effective_limit,
        flagged_frames=sum(bool(r['acceptance_flags']) for r in rows),excluded_observations=sum(len(r['excluded_observation_ids']) for r in rows),
        player_frames=sum(r['mode']=='player' for r in rows),largest_steps=sorted(steps,reverse=True)[:10],
        selected_pixel_mean=float(np.mean([e for r in rows for e in r['selected_pixel_errors']])),
        player_candidate_audit=result.get('player_candidate_audit'),warning='Core beam/URTS with optional bounded regional recovery; no independent ground truth')
    a.output.mkdir(parents=True);write_json(a.output/'episode.json',result);write_json(a.output/'summary.json',report)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
