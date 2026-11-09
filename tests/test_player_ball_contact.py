import numpy as np
from soccer_analyzer.tracking.player_ball_contact import annotate_contacts
from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig


def frames(turn=True,player=True):
    rows=[]
    for k in range(31):
        t=k*.04
        point=np.array([500+200*min(t,.4),500+200*max(0,t-.4)]) if turn else np.array([500+200*t,500])
        obs=[] if k==11 else [dict(camera_id='a',pixel_xy=point.tolist(),confidence=.7)]
        players=[dict(camera_id='a',track_id='a:4',bbox=[550,450,610,540],observed=True)] if player else []
        rows.append(dict(timestamp_s=t,observations=obs,players=players))
    return rows


def test_gap_contact_and_no_owner_claim():
    r=annotate_contacts(frames())
    event=min(r['events'],key=lambda e:abs(e['timestamp_s']-.4))
    assert abs(event['timestamp_s']-.4)<=.04
    assert event['confirmed_contact'] is False
    assert all(r['owner'] is None for r in r['relationships'])
    assert event['evidence'][0]['player_candidates'][0]['track_id']=='a:4'


def test_proximity_alone_and_turn_alone_not_contact():
    assert not annotate_contacts(frames(turn=False))['events']
    assert not annotate_contacts(frames(player=False))['events']


def test_contact_impulse_changes_direction_despite_one_frame_gap():
    def project(cam,x):
        return 50*np.array([x[0],x[2]]) if cam=='a' else 50*np.array([x[1],x[2]])
    rows=[]
    for k in range(26):
        t=k*.04;xyz=np.array([10+4*min(t,.4),5+6*max(0,t-.4),0])
        obs=[] if k==11 else [dict(camera_id=c,pixel_xy=project(c,xyz).tolist()) for c in ['a','b']]
        rows.append(dict(timestamp_s=t,observations=obs))
    event=dict(event_id='test-contact',timestamp_s=.4,evidence=[dict(player_candidates=[dict(track_id='a:4')])])
    rows[11]['contact_event']=event
    e=OfflineBallIMM(project,OfflineConfig(pixel_sigma=1,beam_width=6))
    r=e.run(rows,[10,5,0,4,0,0],np.eye(6)*.001)
    selected=[f for f in r['frames'] if f.get('contact')]
    assert selected
    v=selected[0]['contact']['velocity_after_mps']
    assert abs(v[0])<1 and v[1]>5
    assert selected[0]['event_boundary']
    assert any(n.get('transition_kind')=='continuation' for n in r['hypothesis_nodes'])
    assert np.linalg.norm(np.array(r['frames'][-1]['smoothed_x'])[:2]-[11.6,8.6])<.2
