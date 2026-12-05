"""
Módulo principal: processamento de vídeo de ponta a ponta.

Fluxo em duas passagens:
  1ª passagem  -> lê o vídeo, roda a estimação de pose frame a frame e guarda os
                  landmarks brutos (T, 33, 4). Não guarda frames => memória baixa.
  Processamento-> limpeza/filtragem das trajetórias + cálculo das métricas.
  2ª passagem  -> relê o vídeo e desenha o esqueleto (com dados FILTRADOS, sem
                  tremulação), os ângulos sobre as articulações, os eventos de
                  contato e um painel (HUD) com as métricas em tempo real.

Uso programático:
    from biomech.video_processor import VideoAnalyzer
    result = VideoAnalyzer(view="lateral", config=cfg).run("corrida.mp4", "outputs/")
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import signal_processing as sp
from .config import LM, SKELETON_EDGES, ProcessingConfig
from .metrics import AnalysisResult, analyze
from .pose_estimator import N_LANDMARKS, PoseEstimator, create_estimator

log = logging.getLogger(__name__)
ProgressFn = Callable[[float, str], None]

# Cores (BGR)
C_LEFT = (255, 140, 0)     # azul-alaranjado p/ lado esquerdo
C_RIGHT = (0, 90, 255)     # laranja-avermelhado p/ lado direito
C_CENTER = (230, 230, 230)
C_TEXT = (255, 255, 255)
C_EVENT = (0, 255, 255)


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    n_frames: int


@dataclass
class AnalysisOutput:
    result: AnalysisResult
    video_path: Optional[Path]
    csv_path: Path
    json_path: Path
    landmarks_path: Path


def read_video_info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    info = VideoInfo(fps=float(fps), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


# ---------------------------------------------------------------------------
# Desenho
# ---------------------------------------------------------------------------
def _color_for(j: int) -> tuple[int, int, int]:
    if j in (LM.NOSE,):
        return C_CENTER
    return C_LEFT if j % 2 == 1 else C_RIGHT  # índices ímpares = esquerda no MediaPipe


def _ok(p) -> bool:
    return p is not None and np.all(np.isfinite(p))


def _ipt(p) -> tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def _put_label(img, text, org, color=C_TEXT, scale=0.55, thick=1):
    """Texto com fundo semitransparente para legibilidade."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    x = int(np.clip(x, 0, img.shape[1] - tw - 4))
    y = int(np.clip(y, th + 4, img.shape[0] - 4))
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 3, y - th - 4), (x + tw + 3, y + base), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_skeleton(img: np.ndarray, pts: np.ndarray, scale: float) -> None:
    thick = max(2, int(3 * scale))
    for a, b in SKELETON_EDGES:
        pa, pb = pts[a, :2], pts[b, :2]
        if _ok(pa) and _ok(pb):
            col = C_CENTER if (a % 2) != (b % 2) else _color_for(a)
            cv2.line(img, _ipt(pa), _ipt(pb), col, thick, cv2.LINE_AA)
    for j in range(11, N_LANDMARKS):
        if _ok(pts[j, :2]):
            cv2.circle(img, _ipt(pts[j, :2]), thick + 2, _color_for(j), -1, cv2.LINE_AA)
            cv2.circle(img, _ipt(pts[j, :2]), thick + 2, (0, 0, 0), 1, cv2.LINE_AA)


def _val(row, key):
    v = row.get(key) if hasattr(row, "get") else None
    return None if v is None or not np.isfinite(v) else float(v)


def draw_frame_annotations(img: np.ndarray, pts: np.ndarray, row, res: AnalysisResult,
                           frame_idx: int, scale: float) -> None:
    """Ângulos sobre as articulações + linhas de referência + marcadores de evento."""
    fs_txt = 0.5 * scale + 0.15
    if res.view == "lateral":
        fsign = res.meta.get("forward_sign", 1.0)
        for s, knee_j, ankle_j, col in (("L", LM.L_KNEE, LM.L_ANKLE, C_LEFT),
                                        ("R", LM.R_KNEE, LM.R_ANKLE, C_RIGHT)):
            k = _val(row, f"knee_flexion_{s}_deg")
            if k is not None and _ok(pts[knee_j, :2]):
                off = int(12 * scale) * (1 if fsign > 0 else -4)
                _put_label(img, f"{s} joelho {k:.0f}", (int(pts[knee_j, 0]) + off,
                                                        int(pts[knee_j, 1])), col, fs_txt)
            if frame_idx in res.events.get("ic", {}).get(s, []) and _ok(pts[ankle_j, :2]):
                cv2.circle(img, _ipt(pts[ankle_j, :2]), int(18 * scale), C_EVENT, 3)
                _put_label(img, "CONTATO", (int(pts[ankle_j, 0]) - 30,
                                            int(pts[ankle_j, 1]) + int(35 * scale)),
                           C_EVENT, fs_txt)
                # Linha vertical do quadril (projeção do CM) p/ visualizar overstriding
                hip = (pts[LM.L_HIP, :2] + pts[LM.R_HIP, :2]) / 2
                if _ok(hip):
                    cv2.line(img, _ipt(hip), (int(hip[0]), img.shape[0]), C_EVENT, 1, cv2.LINE_AA)
                    cv2.line(img, (int(hip[0]), int(pts[ankle_j, 1])), _ipt(pts[ankle_j, :2]),
                             C_EVENT, 2, cv2.LINE_AA)

        # Tronco: linha vertical de referência a partir do quadril
        hip = (pts[LM.L_HIP, :2] + pts[LM.R_HIP, :2]) / 2
        sh = (pts[LM.L_SHOULDER, :2] + pts[LM.R_SHOULDER, :2]) / 2
        tr = _val(row, "trunk_lean_deg")
        if _ok(hip) and _ok(sh) and tr is not None:
            L = np.linalg.norm(sh - hip)
            cv2.line(img, _ipt(hip), (int(hip[0]), int(hip[1] - L)), (180, 180, 180), 1, cv2.LINE_AA)
            cv2.line(img, _ipt(hip), _ipt(sh), (0, 255, 0), max(2, int(2 * scale)), cv2.LINE_AA)
            _put_label(img, f"tronco {tr:.1f}", (int(sh[0]) + 10, int(sh[1]) - 10),
                       (0, 255, 0), fs_txt)
    else:  # posterior
        for s, knee_j, hip_j, ankle_j, col in (
                ("L", LM.L_KNEE, LM.L_HIP, LM.L_ANKLE, C_LEFT),
                ("R", LM.R_KNEE, LM.R_HIP, LM.R_ANKLE, C_RIGHT)):
            v = _val(row, f"fppa_{s}_deg")
            if v is not None and _ok(pts[knee_j, :2]):
                # linha quadril-tornozelo (alinhamento ideal)
                if _ok(pts[hip_j, :2]) and _ok(pts[ankle_j, :2]):
                    cv2.line(img, _ipt(pts[hip_j, :2]), _ipt(pts[ankle_j, :2]),
                             (180, 180, 180), 1, cv2.LINE_AA)
                label = "valgo" if v >= 0 else "varo"
                _put_label(img, f"{s} {label} {abs(v):.0f}",
                           (int(pts[knee_j, 0]) - 40, int(pts[knee_j, 1]) - 12), col, fs_txt)
            if frame_idx in res.events.get("midstance", {}).get(s, []) and _ok(pts[ankle_j, :2]):
                cv2.circle(img, _ipt(pts[ankle_j, :2]), int(18 * scale), C_EVENT, 3)
        if _ok(pts[LM.L_HIP, :2]) and _ok(pts[LM.R_HIP, :2]):
            cv2.line(img, _ipt(pts[LM.L_HIP, :2]), _ipt(pts[LM.R_HIP, :2]), (0, 255, 0), 2)


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def draw_hud(img: np.ndarray, res: AnalysisResult, row, t: float, scale: float) -> None:
    """Painel fixo no canto superior esquerdo com métricas globais + instantâneas."""
    s = res.summary
    lines = [f"t = {t:5.2f} s   |   vista {res.view}"]
    if not res.metrics_valid:
        # putText do OpenCV não desenha acentos
        lines.append("!! " + _ascii(res.gait.message))
    if not res.metrics_valid:
        pass  # só o aviso; valores instantâneos não fazem sentido sem corrida
    elif s.get("cadence_spm"):
        lines.append(f"Cadencia: {s['cadence_spm']:.0f} spm")
    if not res.metrics_valid:
        pass
    elif res.view == "lateral":
        tr = _val(row, "trunk_lean_deg")
        if tr is not None:
            lines.append(f"Tronco (inst.): {tr:5.1f} deg")
        if s.get("overstride_cm") is not None:
            lines.append(f"Overstride medio: {s['overstride_cm']:.1f} cm")
        elif s.get("overstride_pct_leg") is not None:
            lines.append(f"Overstride medio: {s['overstride_pct_leg']:.0f}% perna")
        if s.get("vertical_oscillation_cm") is not None:
            lines.append(f"Osc. vertical: {s['vertical_oscillation_cm']:.1f} cm")
    else:
        if s.get("knee_valgus_deg") is not None:
            lines.append(f"Valgo max (apoio): {s['knee_valgus_deg']:.1f} deg")
        if s.get("pelvic_drop_deg") is not None:
            lines.append(f"Queda pelvica: {s['pelvic_drop_deg']:.1f} deg")

    fsc = 0.5 * scale + 0.15
    lh = int(26 * scale + 6)
    w = int(max(330, 9.5 * max(len(x) for x in lines)) * scale + 40)
    overlay = img.copy()
    cv2.rectangle(overlay, (8, 8), (8 + w, 8 + lh * len(lines) + 10), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, txt in enumerate(lines):
        color = (60, 60, 255) if txt.startswith("!!") else C_TEXT
        cv2.putText(img, txt, (16, 8 + lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fsc,
                    color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
class VideoAnalyzer:
    def __init__(self, view: str = "lateral", config: Optional[ProcessingConfig] = None,
                 estimator: Optional[PoseEstimator] = None):
        if view not in ("lateral", "posterior"):
            raise ValueError("view deve ser 'lateral' ou 'posterior'")
        self.view = view
        self.cfg = config or ProcessingConfig()
        self._estimator = estimator

    # -- 1ª passagem --------------------------------------------------------
    def extract_landmarks(self, video_path: str | Path,
                          progress: Optional[ProgressFn] = None) -> tuple[np.ndarray, VideoInfo]:
        info = read_video_info(video_path)
        est = self._estimator or create_estimator(self.cfg.pose_backend,
                                                  variant=self.cfg.model_variant)
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                lm = est.process(frame, int(1000 * i / info.fps))
                if lm is None:
                    lm = np.full((N_LANDMARKS, 4), np.nan)
                    lm[:, 3] = 0.0
                frames.append(lm)
                i += 1
                if progress and info.n_frames and i % 5 == 0:
                    progress(min(i / info.n_frames, 1.0) * 0.6, f"Estimando pose: frame {i}/{info.n_frames}")
        finally:
            cap.release()
            if self._estimator is None:
                est.close()
        if not frames:
            raise ValueError("Nenhum frame lido do vídeo.")
        info.n_frames = len(frames)
        return np.stack(frames), info

    # -- Processamento ------------------------------------------------------
    def compute(self, raw: np.ndarray, fps: float) -> tuple[np.ndarray, AnalysisResult]:
        clean = sp.clean_landmarks(raw, fps, self.cfg.min_visibility, self.cfg.filter_cutoff_hz,
                                   self.cfg.filter_order, self.cfg.max_gap_s)
        detected = np.isfinite(clean[:, LM.L_HIP, 0]).mean()
        if detected < 0.3:
            raise ValueError(f"Corredor detectado em apenas {detected:.0%} dos frames. "
                             "Verifique enquadramento/iluminação.")
        result = analyze(clean, raw, fps, self.view, self.cfg)
        result.meta["detection_rate"] = float(detected)
        if result.gait is not None:
            log.info("Verificação de corrida: %s", result.gait.message)
        return clean, result

    # -- 2ª passagem --------------------------------------------------------
    def render_video(self, video_path: str | Path, clean: np.ndarray, result: AnalysisResult,
                     out_path: Path, progress: Optional[ProgressFn] = None) -> Path:
        info = read_video_info(video_path)
        cap = cv2.VideoCapture(str(video_path))
        tmp_path = out_path.with_name(out_path.stem + "_raw.mp4")
        writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                                 (info.width, info.height))
        scale = max(info.width, info.height) / 1280.0 + 0.4
        ts = result.timeseries
        records = ts.to_dict("records")
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or i >= len(clean):
                    break
                row = records[i]
                draw_skeleton(frame, clean[i], scale)
                if self.cfg.draw_angles:
                    draw_frame_annotations(frame, clean[i], row, result, i, scale)
                draw_hud(frame, result, row, i / info.fps, scale)
                writer.write(frame)
                i += 1
                if progress and i % 5 == 0:
                    progress(0.6 + 0.35 * i / len(clean), f"Renderizando vídeo: frame {i}/{len(clean)}")
        finally:
            cap.release()
            writer.release()

        if self.cfg.export_h264 and _transcode_h264(tmp_path, out_path):
            tmp_path.unlink(missing_ok=True)
        else:
            shutil.move(tmp_path, out_path)
        return out_path

    # -- Orquestração -------------------------------------------------------
    def run(self, video_path: str | Path, out_dir: str | Path,
            render: bool = True, progress: Optional[ProgressFn] = None) -> AnalysisOutput:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(video_path).stem

        raw, info = self.extract_landmarks(video_path, progress)
        clean, result = self.compute(raw, info.fps)
        result.meta.update(width=info.width, height=info.height, source=str(video_path),
                           pose_backend=(type(self._estimator).__name__ if self._estimator
                                         else self.cfg.pose_backend))

        landmarks_path = out_dir / f"{stem}_landmarks.npz"
        np.savez_compressed(landmarks_path, raw=raw, clean=clean, fps=info.fps)
        csv_path = out_dir / f"{stem}_timeseries.csv"
        result.timeseries.to_csv(csv_path, index=False)
        json_path = out_dir / f"{stem}_metrics.json"
        json_path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False,
                                        default=_json_default))

        video_out = None
        if render:
            video_out = self.render_video(video_path, clean, result,
                                          out_dir / f"{stem}_analise.mp4", progress)
        if progress:
            progress(1.0, "Concluído")
        return AnalysisOutput(result, video_out, csv_path, json_path, landmarks_path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _transcode_h264(src: Path, dst: Path) -> bool:
    """Converte para H.264 (yuv420p) para reprodução em navegadores/Streamlit."""
    exe = _ffmpeg_exe()
    if not exe:
        log.warning("ffmpeg indisponível: vídeo mantido em MPEG-4 (mp4v).")
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
           "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except (subprocess.CalledProcessError, OSError) as e:
        log.warning("Falha no transcode H.264: %s", e)
        return False
