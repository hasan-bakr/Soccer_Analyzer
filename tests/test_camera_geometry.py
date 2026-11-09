import json
from pathlib import Path
import numpy as np
import pytest
from soccer_analyzer.geometry import CameraGeometry


def test_saved_matrices_unchanged():
    g=CameraGeometry.load()
    data=json.loads((Path(__file__).resolve().parents[1]/'assets/calibration/cameras.json').read_text())
    for c,m in g.models.items():
        assert np.array_equal(m.K,data['cameras'][c]['K'])
        assert np.array_equal(m.dist,data['cameras'][c]['dist'])
        assert np.array_equal(m.world_to_cam,data['cameras'][c]['world_to_cam'])
    assert not g.geometry_health['physically_validated']


def test_projection_stereo_and_ground_roundtrip():
    g=CameraGeometry.load()
    for h in [0.,.5,2.]:
        xyz=np.array([21.,11.65,h/g.z_height_sign])
        points=[g.reproject_point(c,xyz) for c in ['cam1','cam2']]
        assert np.allclose(g.triangulate_ball_point(*points),xyz,atol=1e-5)
        assert g.epipolar_distance(*points)<1e-5
        if h==0:
            for c,p in zip(['cam1','cam2'],points):
                xy=g.field_to_world_xy(g.project_ground_point(c,p))
                assert np.allclose(xy,xyz[:2],atol=1e-5)


def test_invalid_transform_rejected(tmp_path):
    data=json.loads((Path(__file__).resolve().parents[1]/'assets/calibration/cameras.json').read_text())
    data['cameras']['cam1']['world_to_cam'][0][0]=2.
    path=tmp_path/'invalid.json';path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='rigid'):
        CameraGeometry.load(path)
