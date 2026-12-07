"""Replay saved UKF observations; no inference or annotation mutations."""
import argparse,json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import cv2
from replay_resources import ReplayBudget,write_json,write_jsonl
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'src'
sys.path[:0]=[str(SRC)]
from soccer_analyzer.geometry import CameraGeometry
from soccer_analyzer.tracking.ball_3d_ukf import Ball3DUKF, BallUKFConfig
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
from soccer_analyzer.tracking.player_ball_contact import annotate_contacts
from soccer_analyzer.tracking.ball_measurement_selection import annotate_measurements, selected_frames, trajectory_quality
from soccer_analyzer.tracking.ball_segment_recovery import refit_segment, pixel_errors, RecoveryConfig, seed_from_failed_trace, reassociate_quality_windows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--camera-size', nargs=3, action='append', default=[],
                   metavar=('CAMERA', 'WIDTH', 'HEIGHT'))
    p.add_argument('--beam-width',type=int,default=12)
    p.add_argument('--player-contact',action='store_true')
    p.add_argument('--player-relationship',action='store_true')
    p.add_argument('--association-imm',action='store_true')
    p.add_argument('--continuous-selection',action='store_true',help='Apply selection to every initialized frame, without legacy baseline gaps')
    p.add_argument('--hard-physics',action='store_true')
    p.add_argument('--local-recovery',action='store_true')
    p.add_argument('--robust-regional-recovery',action='store_true',help='Experimental anchored, rewound regional repair; v5 policy remains default')
    p.add_argument('--measurement-selection',action='store_true')
    p.add_argument('--stereo-context',type=int,default=5)
    p.add_argument('--memory-limit-gib',type=float,default=3.)
    p.add_argument('--reserve-memory-gib',type=float,default=2.)
    args=p.parse_args()
    budget=ReplayBudget(args.memory_limit_gib,args.reserve_memory_gib).acquire()
    print(f'Local replay: one process, virtual memory limit {budget.effective_limit/2**30:.2f} GiB',flush=True)
    code_paths=[Path(__file__),* (SRC/'soccer_analyzer/tracking').glob('ball_*.py'),SRC/'soccer_analyzer/tracking/player_ball_relationship.py',SRC/'soccer_analyzer/tracking/player_ball_contact.py']
    code_hashes={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in code_paths}
    if args.output.exists(): raise ValueError('Use a new output directory; preserve old runs')
    geo=CameraGeometry.load(args.calibration)
    rotation_vectors = {
        cam: cv2.Rodrigues(model.world_to_cam[:3, :3])[0]
        for cam, model in geo.models.items()
    }

    def project_many(cam, points):
        xyz = np.asarray(points, float).copy()
        xyz[:, 2] /= geo.z_height_sign
        model = geo.models[cam]
        rotation = model.world_to_cam[:3, :3]
        translation = model.world_to_cam[:3, 3]
        depth = xyz @ rotation[2] + translation[2]
        valid = np.isfinite(xyz).all(axis=1) & (depth > .01)
        result = np.full((len(xyz), 2), np.nan)
        if valid.any():
            pixels, _ = cv2.projectPoints(xyz[valid], rotation_vectors[cam], translation, model.K, model.dist)
            result[valid] = pixels.reshape(-1, 2)
        return result

    def project(cam, point):
        xyz = np.asarray(point, float).copy()
        xyz[2] /= geo.z_height_sign
        model = geo.models[cam]
        translation = model.world_to_cam[:3, 3]
        if (model.world_to_cam[:3, :3] @ xyz + translation)[2] <= .01:
            return np.full(2, np.nan)
        pixels, _ = cv2.projectPoints(xyz.reshape(1, 3), rotation_vectors[cam], translation, model.K, model.dist)
        return pixels.reshape(2)

    source=[json.loads(l) for l in args.input.read_text().splitlines() if l.strip()]
    frames=[dict(timestamp_s=r['timestamp_s'],observations=r['observations'],players=r.get('players',[]),
                 **({'player_motion':r['player_motion']} if r.get('player_motion') else {})) for r in source]
    if args.measurement_selection:
        sizes = {name: (int(width), int(height)) for name, width, height in args.camera_size}
        cameras = {o['camera_id'] for f in frames for o in f['observations']}
        if not cameras <= sizes.keys() or any(min(size) <= 0 for size in sizes.values()):
            p.error('--measurement-selection requires positive --camera-size CAMERA WIDTH HEIGHT per observed camera')
        frames=annotate_measurements(frames,geo.models,sizes)
    for k in range(2,len(frames)):
        evidence=[]
        for cam in {o['camera_id'] for o in frames[k]['observations']}:
            seq=[next((o for o in frames[j]['observations'] if o['camera_id']==cam),None) for j in range(k-2,k+1)]
            if any(o is None or o.get('confidence',0)<.8 for o in seq):continue
            dt1=frames[k-1]['timestamp_s']-frames[k-2]['timestamp_s'];dt2=frames[k]['timestamp_s']-frames[k-1]['timestamp_s']
            if not (0<dt1<=.1 and 0<dt2<=.1):continue
            v1=(np.array(seq[1]['pixel_xy'])-seq[0]['pixel_xy'])/dt1
            v2=(np.array(seq[2]['pixel_xy'])-seq[1]['pixel_xy'])/dt2
            if np.linalg.norm(v2-v1)>200 and max(np.linalg.norm(v1),np.linalg.norm(v2))<6000:
                evidence.append(dict(camera_id=cam,pixel_velocity_change=float(np.linalg.norm(v2-v1))))
        frames[k]['motion_event_candidate']=bool(evidence)
        frames[k]['motion_event_evidence']=evidence
    contact_report=annotate_contacts(frames) if args.player_contact else None
    if contact_report:
        for event in contact_report['events']:
            frames[event['transition_index']]['contact_event']=event
    dimensions = dict(field_length_m=geo.field_length_m, field_width_m=geo.field_width_m)
    baseline=Ball3DUKF(project, BallUKFConfig(**dimensions), project_many=project_many);post=[];base_rows=[]
    for r,f in zip(source,frames):
        result=baseline.step(f['timestamp_s'],f['observations'],r.get('stereo_seed'))
        base_rows.append(result)
        post.append(None if result['xyz_m'] is None else (baseline.x.copy(),baseline.P.copy(), 'air' if baseline.airborne else 'ground'))
    engine=OfflineBallIMM(project,OfflineConfig(**dimensions, serialize_hypotheses=False,beam_width=args.beam_width,soft_physics=not args.hard_physics,measurement_selection=args.measurement_selection,player_relationship=args.player_relationship,association_imm=args.association_imm), project_many=project_many)
    args.output.mkdir(parents=True)
    merged=[dict(r,offline_applied=False,players=f.get('players',[]),observations=f['observations'],epipolar=f.get('epipolar'),returned_cameras=f.get('returned_cameras',[])) for r,f in zip(base_rows,frames)]
    if contact_report:
        (args.output/'player_contacts.json').write_text(json.dumps(contact_report,indent=2))
        for r,relation in zip(merged,contact_report['relationships']):r['player_relationship']=relation
    episodes=[];recoveries=[];player_audits=[];k=1
    while k<len(frames):
        if (not args.continuous_selection and len(frames[k]['observations'])>=2 and not frames[k].get('contact_event') and not (args.measurement_selection and (frames[k].get('conflict_id') or frames[k].get('motion_event_candidate')))) or post[k-1] is None:
            k+=1;continue
        start=k-1;j=k;streak=0
        while j<len(frames):
            stereo_ok=len(frames[j]['observations'])==2 and not (args.measurement_selection and frames[j].get('epipolar') and frames[j]['epipolar'].get('normalized',0)>3.)
            streak=streak+1 if stereo_ok else 0
            pending=[q['contact_event']['timestamp_s'] for q in frames[start+1:j+1] if q.get('contact_event')]
            future_ready=not pending or frames[j]['timestamp_s']-max(pending)>=engine.config.contact_fit_window_s
            if streak>=args.stereo_context and future_ready:break
            j+=1
        end=min(j,len(frames)-1)
        x,P,mode=post[start]
        result=None;failure=None
        def clean(v):
            if isinstance(v,np.ndarray):return clean(v.tolist())
            if isinstance(v,np.generic):return clean(v.item())
            if isinstance(v,dict):return {key:clean(value) for key,value in v.items()}
            if isinstance(v,(list,tuple)):return [clean(value) for value in v]
            if isinstance(v,(float,np.floating)) and not np.isfinite(v):return None
            return v
        try:
            result=engine.run(frames[start:end+1],x,P,mode)
        except ValueError as e:
            failure=str(e)
            trace=clean(engine.trace)
            write_json(args.output/f'failed_{start:06d}_{end:06d}.json',trace)
            # Retain a valid prefix instead of discarding the whole interval.
            stop=trace.get('failure',{}).get('index',1)
            if stop>1:
                prefix=engine.run(frames[start:start+stop],x,P,mode)
                for index,row in enumerate(prefix['frames'],start):
                    row.update(solution_status='provisional',source='preserved_prefix')
                    merged[index].update(offline_applied=True,offline=row)
        if args.local_recovery:
            states=[r['smoothed_x'] for r in result['frames']] if result else []
            errors=pixel_errors(project,selected_frames(frames[start:end+1],result['frames']),states) if states else [1e6]
            contact_present=any(f.get('contact_event') for f in frames[start+1:end+1])
            quality=trajectory_quality(project,frames[start:end+1],result['frames'],engine.config.pixel_sigma) if result and args.measurement_selection else []
            quality_reopen=any(set(r.get('acceptance_flags',[])) & {'local_position_velocity_conflict','selected_measurement_mismatch','no_target_measurement'} for r in quality)
            needs_recovery=failure is not None or contact_present or quality_reopen or (errors and np.mean(errors)>24.)
            if needs_recovery:
                original_end=end
                # A short future context can reopen a failed segment. Stereo
                # remains pixel evidence; no extra triangulated XYZ factor.
                target=min(frames[start]['timestamp_s']+2.,frames[end]['timestamp_s']+.28)
                while end+1<len(frames) and frames[end+1]['timestamp_s']<=target:end+=1
                try:
                    expanded=engine.run(frames[start:end+1],x,P,mode)
                except ValueError:
                    expanded=seed_from_failed_trace(engine,frames[start:end+1])
                if expanded is not None:
                    # Reopened beam sees ALL raw observations, not the previous
                    # selection. Retain this reassociation even if refit fails.
                    if quality_reopen and not expanded.get('seed_only'):
                        result=expanded;failure=None;original_end=end
                    repaired,audit=refit_segment(engine,frames[start:end+1],x,P,expanded['frames'])
                    audit.update(start=start,end=end,previous_end=original_end,reopened=failure is not None,
                                 trigger='failed' if failure else 'quality_reassociation' if quality_reopen else 'contact' if contact_present else 'persistent_pixel_error',
                                 right_stereo_frames=sum(len(f['observations'])==2 for f in frames[original_end+1:end+1]))
                    if repaired is not None:
                        expanded['frames']=repaired;expanded['recovery']=audit;result=expanded;failure=None
                    elif result is None and not expanded.get("seed_only"):
                        result=expanded;failure=None
                    else:end=original_end
                    recoveries.append(audit)
                else:
                    recoveries.append(dict(start=start,end=end,accepted=False,reopened=failure is not None,reason='expanded_beam_failed'))
                    end=original_end
        if result is not None:
            if result.get('player_candidate_audit') is not None:
                player_audits.append(dict(start=start,end=end,stage='beam_before_local_refit',**result['player_candidate_audit']))
            if args.measurement_selection:
                if args.local_recovery:
                    result['frames'],result['regional_reassociation']=reassociate_quality_windows(engine,frames[start:end+1],result['frames'],robust=args.robust_regional_recovery)
                result['frames']=trajectory_quality(project,frames[start:end+1],result['frames'],engine.config.pixel_sigma)
            write_json(args.output/f'episode_{start:06d}_{end:06d}.json',result)
            for index,row in enumerate(result['frames'],start):
                row['segment_id']=f'{start:06d}_{end:06d}'
                merged[index].update(offline_applied=True,offline=row)
            episodes.append(dict(start=start,end=end,status='complete'))
            print('episode',start,end,'complete', 'refit' if result.get('recovery') else '',flush=True)
        else:
            episodes.append(dict(start=start,end=end,status='failed',reason=failure))
            for index in range(start,end+1):
                merged[index]['solution_status']='unresolved' if not merged[index].get('offline') else 'provisional'
            print('episode',start,end,'failed:',failure,flush=True)
        # A selected endpoint is the next anchor; do not reset to the stale
        # baseline immediately after a successful offline contact correction.
        if episodes[-1]['status']=='complete':
            last=result['frames'][-1]
            if args.player_relationship and last.get('player_relationship'):
                frames[end]['relationship_anchor']=last['player_relationship']
            post[end]=(np.array(last['smoothed_x']),np.array(last['smoothed_P']),last['mode'])
            if args.player_contact:
                # Feed the selected endpoint to the following baseline, rather
                # than immediately returning to the old pre-contact velocity.
                continuation=Ball3DUKF(project, BallUKFConfig(**dimensions), project_many=project_many)
                continuation.x=post[end][0].copy();continuation.P=post[end][1].copy()
                continuation.time=frames[end]['timestamp_s'];continuation.airborne=last['mode']=='air'
                real=[q['timestamp_s'] for q in frames[:end+1] if q['observations']]
                stereo=[q['timestamp_s'] for q in source[:end+1] if q.get('stereo_seed') is not None]
                continuation.last_real=real[-1] if real else continuation.time
                continuation.last_stereo=stereo[-1] if stereo else continuation.time
                for jj in range(end+1,len(frames)):
                    ff=frames[jj];rr=continuation.step(ff['timestamp_s'],ff['observations'],source[jj].get('stereo_seed'))
                    merged[jj].update(rr)
                    post[jj]=None if rr['xyz_m'] is None else (continuation.x.copy(),continuation.P.copy(),'air' if continuation.airborne else 'ground')
        write_json(args.output/'progress.json',dict(last_completed_frame=end,total_frames=len(frames),episodes=episodes))
        k=end+1
    write_json(args.output/'recoveries.json',recoveries)
    write_json(args.output/'player_candidate_audits.json',player_audits)
    write_jsonl(args.output/'frames.jsonl',merged)
    summary=dict(robust_regional_recovery=args.robust_regional_recovery,player_candidate_attempts=len(player_audits),player_candidate_accepted=sum(a['accepted'] for a in player_audits),memory_limit_bytes=budget.effective_limit,code_sha256=code_hashes,episodes=episodes,measurement_selection=args.measurement_selection,local_recovery=args.local_recovery,recovery_attempts=len(recoveries),recovery_accepted=sum(r.get("accepted",False) for r in recoveries),frames=len(frames),config=asdict(engine.config),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        calibration_path=str(args.calibration),calibration_sha256=hashlib.sha256(args.calibration.read_bytes()).hexdigest(),motion_event_candidates=sum(bool(f.get('motion_event_candidate')) for f in frames),calibration_verified=False,synchronization_verified=False,
        continuous_selection=args.continuous_selection,player_relationship_enabled=args.player_relationship,
        generated_player_motion_frames=sum(bool(r.get('offline',{}).get('player_motion')) for r in merged),
        selected_player_mode_frames=sum(r.get('offline',{}).get('mode')=='player' for r in merged),
        player_contact_enabled=args.player_contact,contact_event_count=len(contact_report['events']) if contact_report else 0,player_motion_frames=sum('player_motion' in f for f in frames),
        warning='Research replay, not production wiring or independently verified 3D accuracy')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
