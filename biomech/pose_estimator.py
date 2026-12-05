"""
Camada de estimação de pose.

Define uma interface (``PoseEstimator``) e uma implementação baseada no
MediaPipe PoseLandmarker (Tasks API). Para trocar por YOLOv8-Pose basta criar
outra classe que implemente ``process(frame_bgr, timestamp_ms)`` retornando um
array (33, 4) no mesmo layout [x_px, y_px, z, visibility] (mapeando os 17
keypoints COCO para os índices do MediaPipe e deixando os demais como NaN).
"""
from __future__ import annotations

import abc
import logging
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

N_LANDMARKS = 33
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_URLS = {
    v: ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")
    for v in ("lite", "full", "heavy")
}


class PoseEstimator(abc.ABC):
    """Interface comum para qualquer backend de pose."""

    @abc.abstractmethod
    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]:
        """Retorna array (33, 4): [x_px, y_px, z, visibility] ou None se ninguém foi detectado."""

    def close(self) -> None:  # pragma: no cover - opcional
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def ensure_model(variant: str = "full") -> Path:
    """Baixa o modelo .task do MediaPipe (uma única vez) para ``models/``."""
    if variant not in MODEL_URLS:
        raise ValueError(f"Variante inválida: {variant!r}. Use lite/full/heavy.")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        log.info("Baixando modelo %s -> %s", MODEL_URLS[variant], path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.rename(path)
    return path


class MediaPipePoseEstimator(PoseEstimator):
    """PoseLandmarker do MediaPipe em modo VIDEO (usa rastreamento temporal)."""

    def __init__(self, variant: str = "full", min_detection_conf: float = 0.5,
                 min_tracking_conf: float = 0.5, model_path: Optional[str] = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = Path(model_path) if model_path else ensure_model(variant)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_conf,
            min_pose_presence_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]:
        # O modo VIDEO exige timestamps estritamente crescentes
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None

        out = np.empty((N_LANDMARKS, 4), dtype=float)
        for i, lm in enumerate(result.pose_landmarks[0]):
            vis = lm.visibility if lm.visibility is not None else 1.0
            out[i] = (lm.x * w, lm.y * h, lm.z * w, vis)
        return out

    def close(self) -> None:
        self._landmarker.close()


def create_estimator(backend: str = "mediapipe", **kwargs) -> PoseEstimator:
    """Fábrica de estimadores (ponto de extensão para YOLOv8-Pose etc.)."""
    if backend == "mediapipe":
        return MediaPipePoseEstimator(**kwargs)
    raise ValueError(f"Backend de pose não suportado: {backend}")
