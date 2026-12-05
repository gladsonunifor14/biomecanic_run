import numpy as np
import pytest

from biomech import signal_processing as sp
from biomech.config import ProcessingConfig
from biomech.gait_check import assess_running
from biomech.metrics import analyze
from biomech.report import build_markdown, evaluate
from tests.synthetic import as_yolo, lateral_gait, posterior_gait


def _clean(lm, fps):
    return sp.clean_landmarks(lm, fps, 0.5, 7.0, 4, 0.25)


def _standing(seconds=8, fps=60, noise=3.0, pan_px=0.0):
    lm, _ = lateral_gait(seconds=seconds, fps=fps)
    still = np.repeat(lm[:1], len(lm), axis=0)
    rng = np.random.default_rng(0)
    still[..., :2] += rng.normal(0, noise, still[..., :2].shape)
    still[..., 0] += np.linspace(0, pan_px, len(lm))[:, None]
    return still, fps


@pytest.mark.parametrize("cadence", [150, 175, 200])
def test_running_is_detected(cadence):
    lm, fps = lateral_gait(cadence_spm=cadence)
    g = assess_running(_clean(lm, fps), fps, "lateral")
    assert g.status == "corrida" and g.is_running and g.confidence > 0.7
    assert g.cadence_estimate_spm == pytest.approx(cadence, rel=0.03)


def test_running_detected_posterior_and_yolo():
    lm, fps = posterior_gait(cadence_spm=170)
    assert assess_running(_clean(lm, fps), fps, "posterior").status == "corrida"
    lm, fps = lateral_gait()
    assert assess_running(_clean(as_yolo(lm), fps), fps, "lateral").status == "corrida"


@pytest.mark.parametrize("view", ["lateral", "posterior"])
def test_standing_person_is_not_running(view):
    lm, fps = _standing()
    g = assess_running(_clean(lm, fps), fps, view)
    assert g.status == "sem_corrida" and not g.is_running and g.reasons


def test_camera_pan_over_standing_person_is_not_running():
    lm, fps = _standing(pan_px=600)
    assert assess_running(_clean(lm, fps), fps, "lateral").status == "sem_corrida"


def test_walking_is_flagged():
    lm, fps = lateral_gait(cadence_spm=110)
    g = assess_running(_clean(lm, fps), fps, "lateral")
    assert g.status == "caminhada" and not g.blocks_metrics


def test_short_or_missing_data_is_insufficient():
    lm, fps = lateral_gait(seconds=1.0)
    assert assess_running(_clean(lm, fps), fps, "lateral").status == "insuficiente"
    lm, fps = lateral_gait()
    lm[:, :, :3] = np.nan
    assert assess_running(lm, fps, "lateral").status == "insuficiente"


def test_metrics_suppressed_without_running():
    lm, fps = _standing()
    res = analyze(_clean(lm, fps), lm, fps, "lateral", ProcessingConfig(runner_height_cm=175))
    assert not res.metrics_valid
    assert all(v is None for v in res.summary.values())
    assert all(len(v) == 0 for sides in res.events.values() for v in sides.values())
    assert evaluate(res) == []
    md = build_markdown(res)
    assert "Nenhuma corrida detectada" in md and "Resumo das métricas" not in md


def test_force_keeps_metrics():
    lm, fps = _standing()
    res = analyze(_clean(lm, fps), lm, fps, "lateral", ProcessingConfig(require_running=False))
    assert res.gait.status == "sem_corrida"
    assert res.metrics_valid and res.summary["trunk_lean_deg"] is not None
    md = build_markdown(res)
    assert "Nenhuma corrida detectada" in md and "Resumo das métricas" in md


def test_running_report_shows_check():
    lm, fps = lateral_gait(cadence_spm=175)
    res = analyze(_clean(lm, fps), lm, fps, "lateral", ProcessingConfig(runner_height_cm=175))
    assert res.metrics_valid and res.summary["cadence_spm"]
    assert "Corrida detectada" in build_markdown(res)
