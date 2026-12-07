import numpy as np
import pytest

from soccer_analyzer.geometry import Camera, CameraGeometry
from soccer_analyzer.player_tracking.association import Config, View, associate
from soccer_analyzer.player_tracking.posture import Measurement, Posture


@pytest.fixture
def geometry():
    g = CameraGeometry()
    g.z_height_sign = 1
    k = np.array([[900, 0, 960], [0, 900, 540], [0, 0, 1.]])
    rotation = np.diag([1., -1., -1.])
    g.models = {}
    for key, x in (("a", -3), ("b", 3)):
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ [x, 0, 8]
        g.models[key] = Camera(k, np.zeros(5), k, transform)
    return g


@pytest.mark.parametrize("top_a,top_b", [(False, False), (True, True), (True, False)])
def test_metric_association_with_reordered_players(geometry, top_a, top_b):
    config = Config(1.76, .08, 3, .025, 12, .35, (1.45, 2.1), .25)

    def view(camera, key, x, top):
        u, v = geometry.reproject_point(camera, (x, 1, 1.76 if top else 0))
        if top:
            box = (u - 10, v, u + 10, v + 30)
            m = Measurement(Posture.BOT_OCCLUDED, False, True, ("u_c", "v_top"), False)
        else:
            box = (u - 10, v - 30, u + 10, v)
            m = Measurement(Posture.CROUCH, True, False, ("u_c", "v_bot"), False)
        return View(camera, key, 10, box, m)

    first = [view("a", 1, 0, top_a), view("a", 2, 2, top_a)]
    second = [view("b", 8, 2, top_b), view("b", 9, 0, top_b)]
    assert [(a, b) for a, b, _ in associate(geometry, first, second, config)] == [
        (1, 9), (2, 8)
    ]


def test_offline_fusion_confirms_and_removes_unsupported_tail(geometry):
    from soccer_analyzer.player_tracking.fusion import fuse

    config = Config(1.76, .08, 3, .025, 12, .35, (1.45, 2.1), .25)
    measurement = Measurement(Posture.CROUCH, True, False, ("u_c", "v_bot"), False)
    ticks = []
    for frame in range(9):
        views = []
        for camera in ("a", "b"):
            u, v = geometry.reproject_point(camera, (frame * .02, 1, 0))
            views.append([View(camera, 1, frame * .04, (u-10, v-30, u+10, v), measurement)])
        ticks.append(tuple(views))
    ticks.append(([], []))
    tracks = fuse(geometry, ticks, config)
    history = tracks[1, 0]
    assert history[-1].frame_index == 8
    assert all(step.accepted for step in history)
    assert history[-1].state[0] == pytest.approx(.16, abs=.05)
    assert np.all(np.linalg.eigvalsh(history[0].covariance) > 0)
