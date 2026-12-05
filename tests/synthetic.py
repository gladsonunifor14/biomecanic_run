"""Gerador de landmarks sintéticos de corrida (sem vídeo) para testes."""
import numpy as np

from biomech.config import LM


def lateral_gait(cadence_spm=175.0, fps=60.0, seconds=8.0, trunk_deg=7.0,
                 osc_px=20.0, direction=1.0, overstride_px=50.0):
    T = int(fps * seconds)
    t = np.arange(T) / fps
    f_step = cadence_spm / 60.0
    lm = np.zeros((T, 33, 4))
    lm[..., 3] = 1.0
    px, py = 500.0, 400.0 - (osc_px / 2) * np.cos(2 * np.pi * f_step * t)  # 1 oscilação/passo
    torso = 220.0
    sx = px + direction * torso * np.sin(np.radians(trunk_deg))
    sy = py - torso * np.cos(np.radians(trunk_deg))
    for side, phase in (("L", 0.0), ("R", np.pi)):
        ph = 2 * np.pi * (f_step / 2) * t + phase
        ankle_x = px + direction * overstride_px * np.cos(ph)
        ankle_y = 760.0 - 40 * np.clip(np.sin(ph), 0, None)
        knee_x = (px + ankle_x) / 2 + direction * 30 * (1 + np.sin(ph))
        knee_y = (py + ankle_y) / 2
        idx = dict(L=(LM.L_HIP, LM.L_KNEE, LM.L_ANKLE, LM.L_HEEL, LM.L_FOOT, LM.L_SHOULDER),
                   R=(LM.R_HIP, LM.R_KNEE, LM.R_ANKLE, LM.R_HEEL, LM.R_FOOT, LM.R_SHOULDER))[side]
        hip, knee, ankle, heel, foot, sh = idx
        lm[:, hip, 0], lm[:, hip, 1] = px, py
        lm[:, knee, 0], lm[:, knee, 1] = knee_x, knee_y
        lm[:, ankle, 0], lm[:, ankle, 1] = ankle_x, ankle_y
        lm[:, heel, 0], lm[:, heel, 1] = ankle_x - direction * 15, ankle_y + 10
        lm[:, foot, 0], lm[:, foot, 1] = ankle_x + direction * 35, ankle_y + 15
        lm[:, sh, 0], lm[:, sh, 1] = sx, sy
    lm[:, LM.NOSE, 0], lm[:, LM.NOSE, 1] = sx + direction * 20, sy - 60
    for ear in (LM.L_EAR, LM.R_EAR):
        lm[:, ear, 0], lm[:, ear, 1] = sx - direction * 10, sy - 65
    return lm, fps


def as_yolo(lm):
    """Simula a saída do YOLOv8-Pose: só os 17 pontos COCO existem."""
    from biomech.pose_estimator import COCO_TO_MEDIAPIPE
    out = np.full_like(lm, np.nan)
    out[..., 3] = 0.0
    keep = list(COCO_TO_MEDIAPIPE.values())
    out[:, keep] = lm[:, keep]
    return out


def posterior_gait(cadence_spm=170.0, fps=60.0, seconds=8.0, valgus_px=25.0):
    """Vista posterior: joelho esquerdo desloca-se medialmente no apoio."""
    T = int(fps * seconds)
    t = np.arange(T) / fps
    f_step = cadence_spm / 60.0
    lm = np.zeros((T, 33, 4))
    lm[..., 3] = 1.0
    cx = 500.0
    for side, phase, sgn in (("L", 0.0, -1), ("R", np.pi, +1)):
        ph = 2 * np.pi * (f_step / 2) * t + phase
        stance = np.clip(np.cos(ph), 0, None)            # 1 no apoio médio
        hip_x, hip_y = cx + sgn * 60, 400.0 + 4 * stance * 0
        ankle_y = 760.0 - 60 * np.clip(-np.cos(ph), 0, None)
        ankle_x = cx + sgn * 50
        knee_x = cx + sgn * 55 - sgn * (valgus_px if side == "L" else 0) * stance
        idx = dict(L=(LM.L_HIP, LM.L_KNEE, LM.L_ANKLE, LM.L_SHOULDER),
                   R=(LM.R_HIP, LM.R_KNEE, LM.R_ANKLE, LM.R_SHOULDER))[side]
        hip, knee, ankle, sh = idx
        lm[:, hip, 0], lm[:, hip, 1] = hip_x, hip_y
        lm[:, knee, 0], lm[:, knee, 1] = knee_x, 580.0
        lm[:, ankle, 0], lm[:, ankle, 1] = ankle_x, ankle_y
        lm[:, sh, 0], lm[:, sh, 1] = cx + sgn * 80, 180.0
    # pelve oscila verticalmente 1x por passo
    osc = 8 * np.cos(2 * np.pi * f_step * t)
    lm[:, [LM.L_HIP, LM.R_HIP], 1] += osc[:, None]
    return lm, fps
