import numpy as np
from soccer_analyzer.tracking.ball_environment import WallSurface,PhysicalEnvironment


def wall(**kwargs):return WallSurface('right',(10,0),(10,20),(-1,0),**kwargs)


def test_continuous_collision_and_oblique_reflection():
    q=wall(height_m=2).contact([9,5,0,10,2,0],.2)
    assert abs(q['time_to_contact_s']-.09)<1e-8
    assert np.allclose(q['proposed_x'][3:5],[-6,1.8])
    assert q['proposed_x'][0]<9.9


def test_goal_net_gap_surface_end_and_departing_ball_do_not_bounce():
    assert wall(kind='net').contact([9,5,0,10,0,0],.2) is None
    assert wall().contact([9,25,0,10,0,0],.2) is None
    assert wall().contact([9,5,0,-10,0,0],.2) is None
    assert PhysicalEnvironment().contact_proposals([50,50,0,10,0,0],1)==[]


def test_unknown_height_does_not_invent_airborne_collision():
    assert wall().contact([9,5,3,10,0,0],.2) is None
    assert wall(height_m=2).contact([9,5,3,10,0,0],.2) is None
    assert wall(height_m=4).contact([9,5,3,10,0,0],.2) is not None


def test_blind_regions_are_camera_local_and_never_walls():
    e=PhysicalEnvironment(blind_regions={'cam1':[[[0,0],[10,0],[10,10],[0,10]]]})
    assert e.camera_visibility('cam1',[5,5])=='blind'
    assert e.camera_visibility('cam2',[5,5])=='unknown'
    assert e.contact_proposals([5,5,0,20,0,0],1)==[]
