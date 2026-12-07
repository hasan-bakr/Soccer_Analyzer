import numpy as np
import pytest

from soccer_analyzer.player_tracking.association import View
from soccer_analyzer.player_tracking.filter import PlayerFilter
from soccer_analyzer.player_tracking.posture import Measurement, Posture


class Geometry:
    z_height_sign = 1

    def reproject_point(self, camera, xyz):
        x, y, height = xyz
        return 100 * x, 400 + 100 * y - 50 * height


def test_position_update_height_learning_and_posture_freeze():
    ukf = PlayerFilter(0, [1, 1, 0, 0, 1.76], np.diag([.1, .1, 1, 1, .04]))
    upright = Measurement(Posture.NONE, True, True, ("u_c", "v_top", "v_bot"), True)
    assert ukf.update(Geometry(), View("a", 1, .1, (105, 420, 135, 520), upright))
    state, _ = ukf.estimate
    assert state[0] > 1.15
    assert state[4] > 1.8

    prone = Measurement(Posture.PRONE, True, False, ("u_c", "v_bot"), False)
    assert ukf.update(Geometry(), View("b", 4, .14, (90, 480, 190, 520), prone))
    new_state, covariance = ukf.estimate
    assert new_state[4] == pytest.approx(state[4])
    assert ukf.probabilities[1] >= .5
    assert np.all(np.linalg.eigvalsh(covariance) > 0)
