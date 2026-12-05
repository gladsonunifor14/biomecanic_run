import numpy as np
import pytest

from biomech import geometry as geo


def test_joint_angle_right_angle():
    assert geo.joint_angle([0, 0], [1, 0], [1, 1]) == pytest.approx(90.0)


def test_knee_flexion_straight_leg_is_zero():
    assert geo.knee_flexion([0, 0], [0, 1], [0, 2]) == pytest.approx(0.0, abs=1e-6)


def test_knee_flexion_vectorized():
    hip = np.array([[0, 0], [0, 0]])
    knee = np.array([[0, 1], [0, 1]])
    ankle = np.array([[0, 2], [1, 1]])
    np.testing.assert_allclose(geo.knee_flexion(hip, knee, ankle), [0, 90], atol=1e-6)


def test_trunk_forward_lean_positive():
    # ombro 10 px à frente (+x) e 100 px acima do quadril (y para baixo)
    ang = geo.segment_angle_from_vertical([10, 0], [0, 100], forward_sign=1)
    assert ang == pytest.approx(np.degrees(np.arctan(0.1)))
    assert geo.segment_angle_from_vertical([10, 0], [0, 100], forward_sign=-1) < 0


def test_shank_angle_ankle_ahead_positive():
    assert geo.shank_angle([0, 0], [10, 100], forward_sign=1) > 0


def test_fppa_sign_valgus_vs_varus():
    # Perna esquerda na imagem (x≈100), linha média em x=200
    hip, ankle = np.array([100, 0]), np.array([100, 200])
    valgus = geo.frontal_plane_projection_angle(hip, [120, 100], ankle, 200)
    varus = geo.frontal_plane_projection_angle(hip, [80, 100], ankle, 200)
    assert valgus > 0 > varus
    assert abs(valgus) == pytest.approx(abs(varus))


def test_nan_propagates():
    assert np.isnan(geo.knee_flexion([np.nan, 0], [0, 1], [0, 2]))
