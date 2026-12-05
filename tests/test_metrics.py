import numpy as np
import pytest

from biomech import signal_processing as sp
from biomech.config import ProcessingConfig
from biomech.metrics import analyze
from tests.synthetic import lateral_gait, posterior_gait


@pytest.mark.parametrize("cadence", [160.0, 175.0, 190.0])
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_lateral_cadence_and_trunk(cadence, direction):
    lm, fps = lateral_gait(cadence_spm=cadence, trunk_deg=7.0, direction=direction)
    res = analyze(lm, lm, fps, "lateral", ProcessingConfig(runner_height_cm=175))
    assert res.summary["cadence_spm"] == pytest.approx(cadence, rel=0.03)
    assert res.summary["trunk_lean_deg"] == pytest.approx(7.0, abs=0.5)
    assert res.meta["forward_sign"] == direction
    assert res.summary["overstride_cm"] > 0
    assert res.summary["vertical_oscillation_cm"] > 0
    assert len(res.cycles["knee_flexion_L"]) >= 3


def test_lateral_works_after_cleaning_with_noise_and_gaps():
    lm, fps = lateral_gait(cadence_spm=172)
    rng = np.random.default_rng(0)
    noisy = lm.copy()
    noisy[..., :2] += rng.normal(0, 2.0, noisy[..., :2].shape)
    noisy[100:105, :, 3] = 0.0  # lacuna curta
    clean = sp.clean_landmarks(noisy, fps, 0.5, 7.0, 4, 0.25)
    assert np.isfinite(clean[100:105, 23, 0]).all()
    res = analyze(clean, noisy, fps, "lateral", ProcessingConfig())
    assert res.summary["cadence_spm"] == pytest.approx(172, rel=0.03)


@pytest.mark.parametrize("cadence", [150.0, 168.0, 185.0])
def test_posterior_detects_left_valgus(cadence):
    lm, fps = posterior_gait(cadence_spm=cadence, valgus_px=25)
    clean = sp.clean_landmarks(lm, fps, 0.5, 7.0, 4, 0.25)
    res = analyze(clean, lm, fps, "posterior", ProcessingConfig())
    assert res.summary["cadence_spm"] == pytest.approx(cadence, rel=0.03)
    assert res.per_side["L"]["knee_valgus_deg"] > 8
    assert abs(res.per_side["R"]["knee_valgus_deg"]) < 2


def test_fft_step_frequency():
    fps = 60
    t = np.arange(0, 10, 1 / fps)
    f = sp.step_frequency_fft(np.sin(2 * np.pi * 2.9 * t), fps)
    assert f == pytest.approx(2.9, abs=0.02)
