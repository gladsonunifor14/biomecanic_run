"""
Camada de estimação de pose.

Define uma interface (``PoseEstimator``) e duas implementações:

- ``MediaPipePoseEstimator``: PoseLandmarker do MediaPipe (Tasks API), 33 pontos,
  inclui calcanhar e ponta do pé.
- ``YoloPoseEstimator``: YOLOv8-Pose (Ultralytics), 17 keypoints COCO mapeados
  para os índices do MediaPipe. Calcanhar/ponta do pé ficam NaN e o restante do
  pipeline usa o tornozelo no lugar deles.

Todas retornam um array (33, 4) no layout [x_px, y_px, z, visibility].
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


# ---------------------------------------------------------------------------
# YOLOv8-Pose
# ---------------------------------------------------------------------------
# Índice COCO (0..16) -> índice MediaPipe (0..32)
COCO_TO_MEDIAPIPE = {
    0: 0,    # nariz
    1: 2,    # olho esquerdo
    2: 5,    # olho direito
    3: 7,    # orelha esquerda
    4: 8,    # orelha direita
    5: 11, 6: 12,    # ombros
    7: 13, 8: 14,    # cotovelos
    9: 15, 10: 16,   # punhos
    11: 23, 12: 24,  # quadris
    13: 25, 14: 26,  # joelhos
    15: 27, 16: 28,  # tornozelos
}
YOLO_VARIANTS = {"lite": "n", "full": "m", "heavy": "x"}


def coco_to_mediapipe(kpts: np.ndarray) -> np.ndarray:
    """Converte (17, 3) [x, y, conf] COCO em (33, 4) no layout do MediaPipe.

    Pontos inexistentes no COCO (calcanhar, ponta do pé, dedos das mãos...)
    ficam com x=y=NaN e visibilidade 0. Não há profundidade: z = 0.
    """
    out = np.full((N_LANDMARKS, 4), np.nan)
    out[:, 3] = 0.0
    for c, m in COCO_TO_MEDIAPIPE.items():
        x, y, conf = kpts[c]
        out[m] = (x, y, 0.0, conf)
    return out


class YoloPoseEstimator(PoseEstimator):
    """YOLOv8-Pose (Ultralytics) com seleção do corredor entre várias pessoas.

    O YOLO detecta todas as pessoas do quadro (útil em pista/rua, onde passam
    outras pessoas). O corredor é escolhido assim:
      - 1º frame: a pessoa com maior (área da caixa × confiança);
      - frames seguintes: a pessoa cujo centro da caixa está mais próximo do
        corredor anterior, desde que dentro de um raio proporcional ao seu
        tamanho; caso contrário, volta ao critério de maior área.

    ``variant``: "lite" (n), "full" (m), "heavy" (x) ou um nome de arquivo
    de pesos (ex.: "yolov8s-pose.pt", "yolo11m-pose.pt").
    """

    def __init__(self, variant: str = "full", min_detection_conf: float = 0.4,
                 device: Optional[str] = None, imgsz: int = 640, **_):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("YOLOv8-Pose requer o pacote 'ultralytics' "
                              "(pip install ultralytics).") from e
        if variant in YOLO_VARIANTS:
            weights = f"yolov8{YOLO_VARIANTS[variant]}-pose.pt"
        else:
            weights = variant
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = Path(weights)
        if not path.is_absolute() and not path.exists():
            path = MODELS_DIR / weights  # Ultralytics baixa os pesos para este caminho
        self._model = YOLO(str(path))
        self._conf = min_detection_conf
        self._device = device
        self._imgsz = imgsz
        self._prev_center: Optional[np.ndarray] = None
        self._prev_size: Optional[float] = None

    def _select(self, boxes: np.ndarray) -> int:
        """Índice da pessoa a seguir. ``boxes``: (N, 5) [x1, y1, x2, y2, conf]."""
        centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
        sizes = np.hypot(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        if self._prev_center is not None:
            dist = np.linalg.norm(centers - self._prev_center, axis=1)
            i = int(np.argmin(dist))
            if dist[i] < 0.5 * self._prev_size:
                return i
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(area * boxes[:, 4]))

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]:
        res = self._model.predict(frame_bgr, conf=self._conf, imgsz=self._imgsz,
                                  device=self._device, verbose=False)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            return None
        boxes = res.boxes.data[:, :5].cpu().numpy()
        kpts = res.keypoints.data.cpu().numpy()  # (N, 17, 3)
        if kpts.shape[-1] == 2:  # modelos sem confiança por keypoint
            kpts = np.concatenate([kpts, np.ones(kpts.shape[:-1] + (1,))], axis=-1)
        i = self._select(boxes)
        b = boxes[i]
        self._prev_center = (b[:2] + b[2:4]) / 2
        self._prev_size = float(np.hypot(b[2] - b[0], b[3] - b[1]))
        return coco_to_mediapipe(kpts[i])


BACKENDS = ("mediapipe", "yolo")


def create_estimator(backend: str = "mediapipe", **kwargs) -> PoseEstimator:
    """Fábrica de estimadores: ``backend`` = "mediapipe" ou "yolo"."""
    if backend == "mediapipe":
        return MediaPipePoseEstimator(**kwargs)
    if backend in ("yolo", "yolov8"):
        return YoloPoseEstimator(**kwargs)
    raise ValueError(f"Backend de pose não suportado: {backend}. Use {BACKENDS}.")
