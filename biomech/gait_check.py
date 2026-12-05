"""
Verificação de validade: o vídeo realmente mostra alguém CORRENDO?

Sem essa checagem, o pipeline encontraria "picos" em qualquer ruído e
reportaria cadência, ângulos etc. mesmo em um vídeo de pessoa parada.

Sinal analisado: a diferença entre os tornozelos esquerdo e direito.
Na corrida as pernas se movem em oposição de fase, então esse sinal oscila
com grande amplitude, uma vez por passada:
  - vista lateral   -> diferença HORIZONTAL (x) entre os tornozelos;
  - vista posterior -> diferença VERTICAL (y) entre os tornozelos (pé em
                       balanço sobe enquanto o outro está apoiado).

O sinal é normalizado pelo comprimento da perna (independe de zoom/resolução)
e avaliado por quatro critérios:
  1. Dados suficientes  : duração com corredor detectado >= ~2 passadas.
  2. Amplitude          : as pernas se movem o bastante em relação à pelve.
  3. Regularidade       : autocorrelação no período da passada (movimento cíclico).
  4. Cadência           : frequência do ciclo compatível com corrida (vs. caminhada).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .config import LM

# Limiares (unidades: comprimentos de perna, coeficiente de autocorrelação, spm)
MIN_VALID_SECONDS = 2.0
MIN_VALID_FRACTION = 0.6
MIN_AMPLITUDE = {"lateral": 0.35, "posterior": 0.12}
REGULARITY_OK = 0.5
REGULARITY_MIN = 0.3
RUNNING_MIN_CADENCE = 135.0          # abaixo disso: provável caminhada
CADENCE_RANGE = (80.0, 260.0)        # faixa de passadas pesquisada na autocorrelação

STATUS_TEXT = {
    "corrida": "Corrida detectada",
    "duvidoso": "Movimento pouco regular – resultados com baixa confiabilidade",
    "caminhada": "Parece caminhada, não corrida",
    "sem_corrida": "Nenhuma corrida detectada no vídeo",
    "insuficiente": "Dados insuficientes para avaliar a corrida",
}
# Status em que as métricas NÃO devem ser reportadas
BLOCKING = ("sem_corrida", "insuficiente")


@dataclass
class GaitCheck:
    status: str                       # chave de STATUS_TEXT
    is_running: bool
    confidence: float                 # 0–1
    reasons: list[str] = field(default_factory=list)
    amplitude_leg: Optional[float] = None
    regularity: Optional[float] = None
    cadence_estimate_spm: Optional[float] = None
    valid_seconds: float = 0.0

    @property
    def blocks_metrics(self) -> bool:
        return self.status in BLOCKING

    @property
    def message(self) -> str:
        return STATUS_TEXT[self.status]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["message"] = self.message
        return d


def _leg_length(lm: np.ndarray) -> Optional[float]:
    vals = []
    for hip, knee, ankle in ((LM.L_HIP, LM.L_KNEE, LM.L_ANKLE), (LM.R_HIP, LM.R_KNEE, LM.R_ANKLE)):
        seg = (np.linalg.norm(lm[:, hip, :2] - lm[:, knee, :2], axis=1)
               + np.linalg.norm(lm[:, knee, :2] - lm[:, ankle, :2], axis=1))
        vals.append(seg)
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else None


def _autocorr_peak(x: np.ndarray, fps: float) -> tuple[Optional[float], Optional[float]]:
    """Maior autocorrelação normalizada no intervalo de períodos de passada.

    Retorna (coeficiente, período em s). Usa normalização "unbiased" (divide
    pelo número de amostras sobrepostas) para não penalizar lags longos.
    """
    x = x - np.mean(x)
    var = np.dot(x, x) / len(x)
    if var <= 0:
        return None, None
    n = len(x)
    lag_min = int(fps * 120.0 / CADENCE_RANGE[1])   # passada = 2 passos
    lag_max = min(int(fps * 120.0 / CADENCE_RANGE[0]), n // 2)
    if lag_max <= lag_min:
        return None, None
    lags = np.arange(lag_min, lag_max + 1)
    ac = np.array([np.dot(x[:-k], x[k:]) / ((n - k) * var) for k in lags])
    # 1º pico local relevante (evita múltiplos do período), senão o máximo global
    best = int(np.argmax(ac))
    for i in range(1, len(ac) - 1):
        if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] >= 0.85 * ac[best]:
            best = i
            break
    return float(ac[best]), float(lags[best] / fps)


def assess_running(lm: np.ndarray, fps: float, view: str) -> GaitCheck:
    """Avalia se as trajetórias (já limpas/filtradas) correspondem a corrida."""
    comp = 0 if view == "lateral" else 1
    d = lm[:, LM.L_ANKLE, comp] - lm[:, LM.R_ANKLE, comp]
    valid = np.isfinite(d)
    valid_s = float(valid.sum() / fps)
    reasons: list[str] = []

    leg = _leg_length(lm)
    if valid_s < MIN_VALID_SECONDS or valid.mean() < MIN_VALID_FRACTION or not leg:
        reasons.append(f"Tornozelos visíveis em apenas {valid_s:.1f} s "
                       f"({valid.mean():.0%} do vídeo); são necessários ≥ "
                       f"{MIN_VALID_SECONDS:.0f} s e ≥ {MIN_VALID_FRACTION:.0%}.")
        return GaitCheck("insuficiente", False, 0.0, reasons, valid_seconds=valid_s)

    # Preenche lacunas restantes para a autocorrelação
    idx = np.arange(len(d))
    d = np.interp(idx, idx[valid], d[valid]) / leg

    amplitude = float(np.percentile(d, 95) - np.percentile(d, 5))
    regularity, period = _autocorr_peak(d, fps)
    cadence = 120.0 / period if period else None
    check = GaitCheck("corrida", True, 1.0, reasons, amplitude, regularity, cadence, valid_s)

    amp_min = MIN_AMPLITUDE[view]
    if amplitude < amp_min:
        reasons.append(f"As pernas quase não se movem (amplitude {amplitude:.2f} × perna; "
                       f"mínimo {amp_min:.2f}). Pessoa parada ou fora de quadro?")
    if regularity is None or regularity < REGULARITY_MIN:
        reasons.append("Movimento das pernas não é cíclico "
                       f"(regularidade {0 if regularity is None else regularity:.2f}; "
                       f"mínimo {REGULARITY_MIN}).")
    if reasons:
        check.status, check.is_running, check.confidence = "sem_corrida", False, 0.0
        return check

    # Confiança: combina amplitude e regularidade (0–1)
    amp_score = min(1.0, amplitude / (2 * amp_min))
    reg_score = min(1.0, (regularity - REGULARITY_MIN) / (0.9 - REGULARITY_MIN))
    check.confidence = round(float(np.clip(0.5 * amp_score + 0.5 * reg_score, 0, 1)), 2)

    if cadence is not None and cadence < RUNNING_MIN_CADENCE:
        check.status, check.is_running = "caminhada", False
        reasons.append(f"Cadência estimada de {cadence:.0f} spm é típica de caminhada "
                       f"(corrida ≳ {RUNNING_MIN_CADENCE:.0f} spm). As faixas de referência "
                       "do relatório são para corrida.")
    elif regularity < REGULARITY_OK:
        check.status = "duvidoso"
        reasons.append(f"Regularidade do ciclo baixa ({regularity:.2f}): ritmo variável, "
                       "trocas de direção ou falhas de detecção.")
    return check
