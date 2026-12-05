"""
Cálculo das métricas biomecânicas a partir das trajetórias filtradas.

Entrada: array (T, 33, 4) já limpo/filtrado (x_px, y_px, z, visibility).
Saída:   ``AnalysisResult`` com séries temporais por frame, eventos da passada,
         resumo das métricas e curvas normalizadas por ciclo (0–100 %).

Vistas suportadas:
  - "lateral"   -> cadência, flexão do joelho (contato/apoio/balanço), tronco,
                   overstriding, ângulo da tíbia, oscilação vertical.
  - "posterior" -> cadência, valgo dinâmico (FPPA), queda pélvica contralateral.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import geometry as geo
from . import signal_processing as sp
from .gait_check import GaitCheck, assess_running
from .config import LEG_LENGTH_RATIO, LM, ProcessingConfig

SIDES = ("L", "R")
_IDX = {
    "L": dict(shoulder=LM.L_SHOULDER, hip=LM.L_HIP, knee=LM.L_KNEE, ankle=LM.L_ANKLE,
              heel=LM.L_HEEL, foot=LM.L_FOOT),
    "R": dict(shoulder=LM.R_SHOULDER, hip=LM.R_HIP, knee=LM.R_KNEE, ankle=LM.R_ANKLE,
              heel=LM.R_HEEL, foot=LM.R_FOOT),
}


@dataclass
class AnalysisResult:
    view: str
    fps: float
    n_frames: int
    timeseries: pd.DataFrame                       # uma linha por frame
    events: dict[str, dict[str, list[int]]]        # {"ic": {"L": [...], "R": [...]}, ...}
    summary: dict[str, Optional[float]]            # métricas agregadas (lado de referência)
    per_side: dict[str, dict[str, Optional[float]]]  # métricas por lado
    cycles: dict[str, np.ndarray] = field(default_factory=dict)  # curvas 0–100 % (n_ciclos, 101)
    meta: dict = field(default_factory=dict)
    gait: Optional[GaitCheck] = None               # verificação "há corrida no vídeo?"
    metrics_suppressed: bool = False               # True => sem corrida, métricas apagadas

    @property
    def metrics_valid(self) -> bool:
        return not self.metrics_suppressed

    def to_dict(self) -> dict:
        return {
            "view": self.view, "fps": self.fps, "n_frames": self.n_frames,
            "gait_check": self.gait.to_dict() if self.gait else None,
            "metrics_suppressed": self.metrics_suppressed,
            "summary": self.summary, "per_side": self.per_side,
            "events": self.events, "meta": self.meta,
        }


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------
def _pt(lm: np.ndarray, j: int) -> np.ndarray:
    return lm[:, j, :2]


def _nanmean(values) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.mean(arr)) if arr.size else None


def _at(series: np.ndarray, frames) -> list[float]:
    return [float(series[f]) for f in frames if not np.isnan(series[f])]


def _normalize_cycles(series: np.ndarray, events: np.ndarray, fps: float,
                      max_cycle_s: float = 1.5) -> np.ndarray:
    """Recorta a série entre eventos consecutivos do mesmo pé (1 ciclo/passada)
    e reamostra cada ciclo para 101 pontos (0–100 %)."""
    cycles = []
    for a, b in zip(events[:-1], events[1:]):
        if (b - a) / fps > max_cycle_s or b - a < 5:
            continue
        seg = series[a:b + 1]
        if np.isnan(seg).mean() > 0.2:
            continue
        x = np.linspace(0, 1, len(seg))
        valid = ~np.isnan(seg)
        cycles.append(np.interp(np.linspace(0, 1, 101), x[valid], seg[valid]))
    return np.array(cycles) if cycles else np.empty((0, 101))


def _side_visibility(raw: np.ndarray, side: str) -> float:
    # Calcanhar fica de fora: não existe no YOLOv8-Pose (COCO 17 pontos)
    idx = [_IDX[side][k] for k in ("hip", "knee", "ankle")]
    return float(np.nanmean(raw[:, idx, 3]))


def _pt_or(lm: np.ndarray, j: int, fallback: int) -> np.ndarray:
    """Ponto ``j``; onde estiver ausente usa ``fallback`` (ex.: calcanhar -> tornozelo).

    Necessário para o YOLOv8-Pose, que não estima calcanhar nem ponta do pé.
    """
    p, f = _pt(lm, j), _pt(lm, fallback)
    return np.where(np.isnan(p), f, p)


def has_foot_landmarks(lm: np.ndarray) -> bool:
    """True se calcanhar e ponta do pé foram estimados (MediaPipe)."""
    return bool(np.isfinite(lm[:, [LM.L_HEEL, LM.R_HEEL, LM.L_FOOT, LM.R_FOOT], 0]).mean() > 0.3)


def _leg_length_px(lm: np.ndarray, side: str) -> Optional[float]:
    hip, knee, ankle = (_pt(lm, _IDX[side][k]) for k in ("hip", "knee", "ankle"))
    length = np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - ankle, axis=1)
    val = np.nanmedian(length) if np.isfinite(length).any() else np.nan
    return float(val) if np.isfinite(val) else None


def _forward_sign(lm: np.ndarray) -> float:
    """Direção de corrida na imagem (+1 = para a direita, −1 = para a esquerda).

    Ordem de critérios (todos funcionam em esteira, onde o quadril não se
    desloca na imagem):
      1. orientação do pé (ponta − calcanhar)          — MediaPipe;
      2. orientação da cabeça (nariz − orelhas)        — MediaPipe e YOLOv8-Pose;
      3. deslocamento da pelve na imagem (pista/rua);
      4. nariz vs. quadril.
    """
    def vote(d) -> Optional[float]:
        d = np.asarray(d)[np.isfinite(d)]
        if d.size < 5 or abs(np.median(d)) < 1e-6:
            return None
        return 1.0 if np.median(d) > 0 else -1.0

    foot = np.concatenate([_pt(lm, _IDX[s]["foot"])[:, 0] - _pt(lm, _IDX[s]["heel"])[:, 0]
                           for s in SIDES])
    ears_x = np.nanmean(np.stack([_pt(lm, LM.L_EAR)[:, 0], _pt(lm, LM.R_EAR)[:, 0]]), axis=0) \
        if np.isfinite(lm[:, [LM.L_EAR, LM.R_EAR], 0]).any() else np.full(len(lm), np.nan)
    head = _pt(lm, LM.NOSE)[:, 0] - ears_x
    pelvis_x = geo.midpoint(_pt(lm, LM.L_HIP), _pt(lm, LM.R_HIP))[:, 0]
    valid = np.isfinite(pelvis_x)
    leg = _leg_length_px(lm, "L") or _leg_length_px(lm, "R") or np.inf
    shift = pelvis_x[valid][-1] - pelvis_x[valid][0] if valid.sum() > 1 else 0.0
    travel = [shift] * 10 if abs(shift) > 2 * leg else []  # cruzou ≥ 2 pernas de distância
    nose_hip = _pt(lm, LM.NOSE)[:, 0] - pelvis_x
    for d in (foot, head, travel, nose_hip):
        v = vote(d)
        if v is not None:
            return v
    return 1.0


def _cadence(events_per_side: list[np.ndarray], pelvis_y: np.ndarray, fps: float,
             cfg: ProcessingConfig) -> tuple[Optional[float], str]:
    """Combina cadência por eventos com a estimativa por FFT da pelve."""
    cad_ev, _ = sp.cadence_from_events(events_per_side, fps, cfg.min_step_time_s)
    f = sp.step_frequency_fft(pelvis_y, fps)
    cad_fft = f * 60.0 if f else None

    if cad_ev and cad_fft:
        ratio = cad_ev / cad_fft
        # Se um dos pés não foi detectado, os "passos" viram passadas (metade)
        if 0.4 < ratio < 0.6:
            return cad_ev * 2, "eventos (pé contralateral inferido) + FFT"
        if 0.85 < ratio < 1.15:
            return cad_ev, "eventos de contato (validado por FFT)"
        return cad_ev, "eventos de contato (diverge da FFT – verificar vídeo)"
    if cad_ev:
        return cad_ev, "eventos de contato"
    if cad_fft:
        return cad_fft, "FFT da oscilação da pelve"
    return None, "indisponível"


# ---------------------------------------------------------------------------
# Vista lateral
# ---------------------------------------------------------------------------
def analyze_lateral(lm: np.ndarray, raw: np.ndarray, fps: float,
                    cfg: ProcessingConfig) -> AnalysisResult:
    T = lm.shape[0]
    t = np.arange(T) / fps
    fs = _forward_sign(lm)

    pelvis = geo.midpoint(_pt(lm, LM.L_HIP), _pt(lm, LM.R_HIP))
    shoulders = geo.midpoint(_pt(lm, LM.L_SHOULDER), _pt(lm, LM.R_SHOULDER))
    trunk = geo.segment_angle_from_vertical(shoulders, pelvis, fs)

    ts = {"time_s": t, "trunk_lean_deg": trunk,
          "pelvis_x": pelvis[:, 0], "pelvis_y": pelvis[:, 1]}

    # Lado mais próximo da câmera = maior visibilidade média (mais confiável)
    vis = {s: _side_visibility(raw, s) for s in SIDES}
    near = max(vis, key=vis.get)

    leg_px = _leg_length_px(lm, near)
    px_per_cm = None
    if cfg.runner_height_cm and leg_px:
        px_per_cm = leg_px / (LEG_LENGTH_RATIO * cfg.runner_height_cm)

    events = {"ic": {}, "to": {}}
    per_side: dict[str, dict] = {}
    cycles = {}

    for s in SIDES:
        idx = _IDX[s]
        hip, knee, ankle = _pt(lm, idx["hip"]), _pt(lm, idx["knee"]), _pt(lm, idx["ankle"])
        # YOLOv8-Pose não tem calcanhar/ponta do pé: usa o tornozelo
        heel = _pt_or(lm, idx["heel"], idx["ankle"])
        foot = _pt_or(lm, idx["foot"], idx["ankle"])

        kflex = geo.knee_flexion(hip, knee, ankle)
        shank = geo.shank_angle(knee, ankle, fs)
        # Overstriding: distância horizontal tornozelo à frente da pelve (centro de massa)
        overstride_px = fs * (ankle[:, 0] - pelvis[:, 0])

        ts[f"knee_flexion_{s}_deg"] = kflex
        ts[f"shank_angle_{s}_deg"] = shank
        ts[f"overstride_{s}_px"] = overstride_px

        ic = sp.detect_initial_contacts_lateral(heel[:, 0], pelvis[:, 0], fs, fps,
                                                cfg.min_step_time_s)
        to = sp.detect_toe_offs_lateral(foot[:, 0], pelvis[:, 0], fs, fps,
                                        cfg.min_step_time_s)
        events["ic"][s], events["to"][s] = ic.tolist(), to.tolist()

        # Picos de flexão: apoio (IC -> TO) e balanço (TO -> próximo IC)
        stance_peaks, swing_peaks = [], []
        for a, b in zip(ic[:-1], ic[1:]):
            tos = to[(to > a) & (to < b)]
            split = int(tos[0]) if len(tos) else a + int(0.4 * (b - a))
            st, sw = kflex[a:split + 1], kflex[split:b + 1]
            if np.isfinite(st).any():
                stance_peaks.append(float(np.nanmax(st)))
            if np.isfinite(sw).any():
                swing_peaks.append(float(np.nanmax(sw)))

        ov = _at(overstride_px, ic)
        leg_s = _leg_length_px(lm, s)
        per_side[s] = {
            "knee_flexion_ic_deg": _nanmean(_at(kflex, ic)),
            "knee_flexion_midstance_deg": _nanmean(stance_peaks),
            "knee_flexion_swing_deg": _nanmean(swing_peaks),
            "shank_angle_ic_deg": _nanmean(_at(shank, ic)),
            "overstride_cm": (_nanmean(ov) / px_per_cm) if (ov and px_per_cm) else None,
            "overstride_pct_leg": (100 * _nanmean(ov) / leg_s) if (ov and leg_s) else None,
            "n_contacts": len(ic),
            "visibility": vis[s],
        }
        cycles[f"knee_flexion_{s}"] = _normalize_cycles(kflex, ic, fps)

    # Cadência e oscilação vertical (passo a passo, entre contatos consecutivos)
    ic_all = np.sort(np.concatenate([np.array(events["ic"][s], dtype=int) for s in SIDES]))
    cadence, cad_method = _cadence([np.array(events["ic"][s]) for s in SIDES],
                                   pelvis[:, 1], fps, cfg)

    osc_px = []
    step_frames = ic_all if len(ic_all) >= 2 else np.array([], dtype=int)
    if len(events["ic"][near]) >= 2 and (len(ic_all) < 4 or cad_method.startswith("eventos (pé")):
        step_frames = np.array(events["ic"][near])  # usa passadas do lado confiável
    for a, b in zip(step_frames[:-1], step_frames[1:]):
        if (b - a) / fps > 1.5:
            continue
        seg = pelvis[a:b + 1, 1]
        if np.isfinite(seg).sum() > 3:
            osc_px.append(float(np.nanmax(seg) - np.nanmin(seg)))
    osc = _nanmean(osc_px)

    summary = {
        "cadence_spm": cadence,
        "trunk_lean_deg": _nanmean([np.nanmedian(trunk)]),
        **{k: per_side[near][k] for k in (
            "knee_flexion_ic_deg", "knee_flexion_midstance_deg", "knee_flexion_swing_deg",
            "shank_angle_ic_deg", "overstride_cm", "overstride_pct_leg")},
        "vertical_oscillation_cm": (osc / px_per_cm) if (osc and px_per_cm) else None,
        "vertical_oscillation_pct_leg": (100 * osc / leg_px) if (osc and leg_px) else None,
    }
    cycles["trunk_lean"] = _normalize_cycles(trunk, np.array(events["ic"][near]), fps)
    cycles["pelvis_y"] = _normalize_cycles(pelvis[:, 1], np.array(events["ic"][near]), fps)

    meta = {"forward_sign": fs, "reference_side": near, "cadence_method": cad_method,
            "foot_landmarks": has_foot_landmarks(lm),
            "leg_length_px": leg_px, "px_per_cm": px_per_cm}
    return AnalysisResult("lateral", fps, T, pd.DataFrame(ts), events, summary,
                          per_side, cycles, meta)


# ---------------------------------------------------------------------------
# Vista posterior
# ---------------------------------------------------------------------------
def analyze_posterior(lm: np.ndarray, raw: np.ndarray, fps: float,
                      cfg: ProcessingConfig) -> AnalysisResult:
    T = lm.shape[0]
    t = np.arange(T) / fps
    l_hip, r_hip = _pt(lm, LM.L_HIP), _pt(lm, LM.R_HIP)
    pelvis = geo.midpoint(l_hip, r_hip)

    ts = {"time_s": t, "pelvis_x": pelvis[:, 0], "pelvis_y": pelvis[:, 1]}
    events = {"midstance": {}}
    per_side: dict[str, dict] = {}
    cycles = {}
    win = max(1, int(0.06 * fps))  # janela ±60 ms em torno do apoio médio

    for s in SIDES:
        idx = _IDX[s]
        other = "R" if s == "L" else "L"
        hip, knee, ankle = _pt(lm, idx["hip"]), _pt(lm, idx["knee"]), _pt(lm, idx["ankle"])
        fppa = geo.frontal_plane_projection_angle(hip, knee, ankle, pelvis[:, 0])
        # Queda pélvica com este pé em apoio: quadril contralateral abaixo => positivo
        drop = geo.line_tilt_deg(hip, _pt(lm, _IDX[other]["hip"]))
        ts[f"fppa_{s}_deg"] = fppa
        ts[f"pelvic_drop_stance_{s}_deg"] = drop

        other_ankle = _pt(lm, _IDX[other]["ankle"])
        ms = sp.detect_midstance_posterior(ankle[:, 1], other_ankle[:, 1], fps,
                                           cfg.min_step_time_s)
        events["midstance"][s] = ms.tolist()

        valg, drops = [], []
        for f in ms:
            a, b = max(0, f - win), min(T, f + win + 1)
            if np.isfinite(fppa[a:b]).any():
                valg.append(float(np.nanmax(fppa[a:b])))   # pico de valgo no apoio
            if np.isfinite(drop[a:b]).any():
                drops.append(float(np.nanmax(drop[a:b])))
        per_side[s] = {
            "knee_valgus_deg": _nanmean(valg),
            "pelvic_drop_deg": _nanmean(drops),
            "n_midstance": len(ms),
        }
        cycles[f"fppa_{s}"] = _normalize_cycles(fppa, ms, fps)

    cadence, cad_method = _cadence([np.array(events["midstance"][s]) for s in SIDES],
                                   pelvis[:, 1], fps, cfg)

    def worst(key):
        vals = [per_side[s][key] for s in SIDES if per_side[s][key] is not None]
        return max(vals) if vals else None

    summary = {
        "cadence_spm": cadence,
        "knee_valgus_deg": worst("knee_valgus_deg"),
        "pelvic_drop_deg": worst("pelvic_drop_deg"),
    }
    meta = {"cadence_method": cad_method,
            "note": "Assume câmera atrás do corredor; métricas resumo = pior lado."}
    return AnalysisResult("posterior", fps, T, pd.DataFrame(ts), events, summary,
                          per_side, cycles, meta)


def analyze(lm_clean: np.ndarray, lm_raw: np.ndarray, fps: float, view: str,
            cfg: ProcessingConfig) -> AnalysisResult:
    if view == "lateral":
        res = analyze_lateral(lm_clean, lm_raw, fps, cfg)
    elif view == "posterior":
        res = analyze_posterior(lm_clean, lm_raw, fps, cfg)
    else:
        raise ValueError("view deve ser 'lateral' ou 'posterior'")

    res.gait = assess_running(lm_clean, fps, view)
    if res.gait.blocks_metrics and cfg.require_running:
        _suppress_metrics(res)
    return res


def _suppress_metrics(res: AnalysisResult) -> None:
    """Sem corrida no vídeo: apaga as métricas (seriam números sem sentido),
    guardando os valores brutos em ``meta`` apenas para depuração."""
    res.metrics_suppressed = True
    res.meta["summary_unvalidated"] = dict(res.summary)
    res.summary = {k: None for k in res.summary}
    for side in res.per_side.values():
        for k, v in side.items():
            if isinstance(v, float) and k != "visibility":
                side[k] = None
    res.events = {kind: {s: [] for s in sides} for kind, sides in res.events.items()}
    res.cycles = {k: np.empty((0, 101)) for k in res.cycles}
