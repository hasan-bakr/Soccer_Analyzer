"""Explicit observed surface topology; point IDs never imply correspondence."""
from dataclasses import asdict, replace
import numpy as np
from .ball_environment import PhysicalEnvironment, WallSurface

# These groups describe visually observed straight runs, not a closed polygon.
OBSERVED_RUNS = {
    'side_y_high': {'cam1': ['P01','P02','P03','P04','P05','P15'],
                    'cam2': ['P01','P02','P03','P04','P05','P06','P15']},
    'side_y_low': {'cam1': ['P08','P09','P10','P11','P12','P14'],
                   'cam2': ['P09','P10','P11','P12','P13','P14']},
    'end_x_low': {'cam1': ['P06','P07']},
    'end_x_high': {'cam2': ['P16','P17']},
}


def fit_observed_run(rows, surface_id, inside=(21.,11.65)):
    """Equal camera weight prevents a dense camera from hiding disagreement.

    The band is a sensitivity envelope, NOT a calibrated statistical posterior.
    Extents stop at observed samples; corners are never extrapolated.
    """
    if len(rows)<2: raise ValueError('At least two marked points required')
    xy=np.array([r['ground_xy_m'] for r in rows],float)
    cams=[r['camera_id'] for r in rows]
    w=np.array([1./cams.count(c) for c in cams]);w/=w.sum()
    centre=np.sum(xy*w[:,None],axis=0)
    _,vectors=np.linalg.eigh((xy-centre).T@((xy-centre)*w[:,None]))
    tangent=vectors[:,-1];normal=np.array([-tangent[1],tangent[0]])
    if normal@(np.asarray(inside)-centre)<0: normal=-normal
    along=(xy-centre)@tangent
    a=centre+along.min()*tangent;b=centre+along.max()*tangent
    residual=(xy-centre)@normal
    sensitivity=[np.sqrt(max(0.,normal@np.asarray(r['covariance_m2'])@normal)) for r in rows]
    sigma=max(.1,float(np.max(np.abs(residual))),float(max(sensitivity)))
    unresolved=surface_id.startswith('end_')
    wall=WallSurface(surface_id,tuple(a),tuple(b),tuple(normal),position_sigma_m=sigma,
                     kind='unresolved_goal_boundary' if unresolved else 'wall')
    return dict(surface=asdict(wall),enabled=not unresolved,
                status='goal_opening_required' if unresolved else 'provisional_observed_wall',
                marks=[dict(camera_id=r['camera_id'],id=r['id']) for r in rows],
                camera_offsets_m={c:float(np.mean(residual[np.array(cams)==c])) for c in sorted(set(cams))},
                residual_max_m=float(np.max(np.abs(residual))),
                uncertainty_kind='sensitivity_envelope_not_calibrated',height_verified=False)


def build_geometry(audit):
    index={(r['camera_id'],r['id']):r for r in audit['points']}
    runs=[]
    for name,groups in OBSERVED_RUNS.items():
        rows=[index[(cam,key)] for cam,keys in groups.items() for key in keys]
        runs.append(fit_observed_run(rows,name))
    return dict(schema='physical_walls_v1',source_sha256=audit['source_sha256'],
                verified=False,playing_field=dict(length_m=42.,width_m=23.3),
                surfaces=runs,blind_regions={},
                notes=['No automatic closure or corner extrapolation.',
                       'End boundaries disabled until goal openings are marked.',
                       'Restitution 0.6 and tangential retention 0.9 are experimental.',
                       'Unknown heights permit only near-ground proposals.',
                       'No automatic collision verdict; free motion must remain a candidate.'])


def load_environment(config):
    if config.get('schema')!='physical_walls_v1':raise ValueError('Unsupported wall schema')
    walls=[WallSurface(**r['surface']) for r in config['surfaces'] if r['enabled']]
    return PhysicalEnvironment(walls,config.get('blind_regions'))


def uncertain_contact_proposals(environment,x,dt,radius_m=.10,gravity=0.):
    """Discrete wall-position alternatives, not probabilities or hard clipping."""
    result=[]
    for wall in environment.walls:
        for offset in (-wall.position_sigma_m,0.,wall.position_sigma_m):
            delta=np.asarray(wall.inward_normal)*offset
            shifted=replace(wall,start=tuple(np.asarray(wall.start)+delta),
                            end=tuple(np.asarray(wall.end)+delta))
            q=shifted.contact(x,dt,radius_m,gravity)
            if q is not None:
                q.update(wall_offset_m=float(offset),experimental=True)
                result.append(q)
    return result


def cut_goal_opening(row, posts_xy, opening_margin_m):
    """Subtract projected mouth interval; never extrapolate observed wall ends.

    Posts are projected onto the uncertain end guide. This does not move the
    goal, and mismatch is retained as extra wall-position uncertainty.
    """
    import copy
    if opening_margin_m<0 or not np.isfinite(opening_margin_m):
        raise ValueError('Finite nonnegative opening margin required')
    s=row['surface'];a=np.array(s['start'],float);b=np.array(s['end'],float)
    posts=np.asarray(posts_xy,float)
    if posts.shape!=(2,2) or not np.isfinite(posts).all():raise ValueError('Two finite ground posts required')
    length=np.linalg.norm(b-a);t=(b-a)/length;n=np.asarray(s['inward_normal'])
    u=(posts-a)@t;low=float(u.min()-opening_margin_m);high=float(u.max()+opening_margin_m)
    mismatch=float(np.max(np.abs((posts-a)@n)))
    pieces=[]
    for label,left,right in [('before_goal',0.,min(length,low)),('after_goal',max(0.,high),length)]:
        if right-left<=1e-6:continue
        r=copy.deepcopy(row);surface=r['surface'];surface.update(
            surface_id=s['surface_id']+'_'+label,start=(a+t*left).tolist(),
            end=(a+t*right).tolist(),kind='wall',
            position_sigma_m=max(float(s['position_sigma_m']),mismatch))
        r.update(enabled=True,status='provisional_wall_with_goal_opening',
                 opening_margin_m=float(opening_margin_m),post_to_wall_mismatch_m=mismatch)
        pieces.append(r)
    return pieces
