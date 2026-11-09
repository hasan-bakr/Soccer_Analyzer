import pytest
pytest.importorskip('ultralytics')
from soccer_analyzer.perception.player_tracks import PlayerTracks


def test_bytetrack_adapter_observations_and_empty_frames():
    tracker=PlayerTracks()
    detections=[dict(box=[100,100,160,250],score=.9)]
    first=tracker.update(detections,'cam1')
    assert len(first)==1
    assert first[0]['bbox']==[100.,100.,160.,250.]
    assert first[0]['camera_id']=='cam1' and first[0]['observed']
    again=tracker.update(detections,'cam1')
    assert again[0]['track_id']==first[0]['track_id']
    assert tracker.update([],'cam1')==[]
