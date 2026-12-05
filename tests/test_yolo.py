import numpy as np
import pytest

from biomech import signal_processing as sp
from biomech.config import LM, ProcessingConfig
from biomech.metrics import analyze
from biomech.pose_estimator import COCO_TO_MEDIAPIPE, YoloPoseEstimator, coco_to_mediapipe
from tests.synthetic import as_yolo, lateral_gait, posterior_gait


def test_coco_mapping():
    kpts = np.column_stack([np.arange(17) * 10.0, np.arange(17) * 20.0, np.full(17, 0.9)])
    out = coco_to_mediapipe(kpts)
    assert out.shape == (33, 4)
    assert out[LM.L_KNEE, 0] == 130 and out[LM.R_ANKLE, 1] == 320  # COCO 13 e 16
    assert np.isnan(out[LM.L_HEEL, 0]) and out[LM.L_HEEL, 3] == 0
    assert len(set(COCO_TO_MEDIAPIPE.values())) == 17


@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_lateral_without_foot_landmarks(direction):
    lm, fps = lateral_gait(cadence_spm=176, trunk_deg=8, direction=direction)
    y = as_yolo(lm)
    clean = sp.clean_landmarks(y, fps, 0.5, 7.0, 4, 0.25)
    res = analyze(clean, y, fps, "lateral", ProcessingConfig(runner_height_cm=175))
    assert res.meta["forward_sign"] == direction          # via nariz − orelhas
    assert res.meta["foot_landmarks"] is False
    assert res.summary["cadence_spm"] == pytest.approx(176, rel=0.03)
    assert res.summary["trunk_lean_deg"] == pytest.approx(8, abs=0.5)
    assert res.summary["knee_flexion_ic_deg"] is not None
    assert res.summary["overstride_cm"] > 0


def test_posterior_with_yolo_layout():
    lm, fps = posterior_gait(cadence_spm=168)
    y = as_yolo(lm)
    res = analyze(sp.clean_landmarks(y, fps, 0.5, 7.0, 4, 0.25), y, fps, "posterior",
                  ProcessingConfig())
    assert res.summary["cadence_spm"] == pytest.approx(168, rel=0.03)
    assert res.per_side["L"]["knee_valgus_deg"] > 8


def test_runner_selection_follows_previous_person():
    est = YoloPoseEstimator.__new__(YoloPoseEstimator)  # sem carregar pesos
    est._prev_center, est._prev_size = None, None
    boxes = np.array([[0, 0, 100, 300, 0.9],      # pessoa grande (corredor)
                      [500, 0, 540, 100, 0.9]])   # pessoa pequena ao fundo
    assert est._select(boxes) == 0
    est._prev_center, est._prev_size = np.array([520, 50]), 110.0
    assert est._select(boxes) == 1  # continua seguindo quem estava sendo seguido
    est._prev_center = np.array([2000, 2000])
    assert est._select(boxes) == 0  # perdeu o alvo -> maior área
