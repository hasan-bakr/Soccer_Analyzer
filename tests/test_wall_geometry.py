import numpy as np
from soccer_analyzer.tracking.wall_geometry import fit_observed_run,load_environment,uncertain_contact_proposals
from soccer_analyzer.tracking.ball_environment import PhysicalEnvironment,WallSurface


def rows():
 return [dict(camera_id=c,id=str(i),ground_xy_m=[x,y],covariance_m2=(np.eye(2)*.04).tolist()) for c,y in [('cam1',-1.),('cam2',-.5)] for i,x in enumerate([2.,10.,20.])]


def test_camera_disagreement_is_preserved_and_line_is_not_playing_boundary():
 r=fit_observed_run(rows(),'side_y_low',inside=(10.,5.));s=r['surface']
 assert np.allclose([s['start'][1],s['end'][1]],-.75)
 assert s['position_sigma_m']>=.25
 assert np.dot(s['inward_normal'],[0,1])>.99
 assert sorted(round(x,2) for x in r['camera_offsets_m'].values())==[-.25,.25]


def test_unresolved_goal_boundary_never_becomes_collision_surface():
 r=fit_observed_run(rows(),'end_x_low',inside=(10.,5.))
 e=load_environment(dict(schema='physical_walls_v1',surfaces=[r]))
 assert not e.walls


def test_position_alternatives_bounce_only_on_approach_and_stay_finite():
 e=PhysicalEnvironment([WallSurface('right',(10,0),(10,20),(-1,0),position_sigma_m=.2)])
 q=uncertain_contact_proposals(e,[9,5,0,10,2,0],.2)
 assert len(q)==3
 assert len(set(round(r['time_to_contact_s'],3) for r in q))==3
 assert all(r['proposed_x'][3]<0 and np.isfinite(r['proposed_x']).all() for r in q)
 assert not uncertain_contact_proposals(e,[9,5,0,-10,2,0],.2)
 assert not uncertain_contact_proposals(e,[9,5,3,10,2,0],.2)


def test_goal_opening_removes_collision_without_extending_wall():
 from soccer_analyzer.tracking.wall_geometry import cut_goal_opening
 row=dict(surface=dict(surface_id='end',start=[10,0],end=[10,20],inward_normal=[-1,0],height_m=None,position_sigma_m=.2,restitution=.6,tangential_retention=.9,kind='unresolved_goal_boundary'),enabled=False)
 pieces=cut_goal_opening(row,[[10,8],[10,12]],.5)
 e=load_environment(dict(schema='physical_walls_v1',surfaces=pieces))
 assert len(e.walls)==2
 assert not e.contact_proposals([9,10,0,10,0,0],.2)
 assert e.contact_proposals([9,15,0,10,0,0],.2)
 assert not e.contact_proposals([9,21,0,10,0,0],.2)
 assert not row['enabled']


def test_goal_mismatch_increases_uncertainty_and_full_opening_removes_wall():
 from soccer_analyzer.tracking.wall_geometry import cut_goal_opening
 row=dict(surface=dict(surface_id='end',start=[10,0],end=[10,20],inward_normal=[-1,0],height_m=None,position_sigma_m=.2,restitution=.6,tangential_retention=.9,kind='unresolved_goal_boundary'),enabled=False)
 pieces=cut_goal_opening(row,[[11,8],[11,12]],.5)
 assert all(r['surface']['position_sigma_m']>=1 for r in pieces)
 assert cut_goal_opening(row,[[10,-2],[10,22]],0)==[]
