"""
Configurações globais e faixas de referência da literatura.

Todas as faixas são *orientativas* — dependem de velocidade, nível do atleta,
calçado e protocolo de filmagem. Elas servem para triagem, não para diagnóstico.

Principais fontes de referência:
- Heiderscheit et al. (2011) MSSE – aumento de cadência reduz cargas em quadril/joelho.
- Souza (2016) Phys Med Rehabil Clin N Am – avaliação de corrida em vídeo 2D.
- Folland et al. (2017) MSSE – inclinação do tronco, oscilação vertical e economia.
- Zeni et al. (2008) Gait Posture – detecção de eventos da passada por coordenadas.
- Dingenen et al. (2018/2019) – FPPA (frontal plane projection angle) e queda pélvica.
- Winter (2009) Biomechanics and Motor Control of Human Movement – antropometria.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Índices dos landmarks do MediaPipe Pose (33 pontos)
# ---------------------------------------------------------------------------
class LM:
    NOSE = 0
    L_EAR, R_EAR = 7, 8
    L_SHOULDER, R_SHOULDER = 11, 12
    L_ELBOW, R_ELBOW = 13, 14
    L_WRIST, R_WRIST = 15, 16
    L_HIP, R_HIP = 23, 24
    L_KNEE, R_KNEE = 25, 26
    L_ANKLE, R_ANKLE = 27, 28
    L_HEEL, R_HEEL = 29, 30
    L_FOOT, R_FOOT = 31, 32  # "foot index" (ponta do pé)


# Pares de landmarks para desenhar o esqueleto
SKELETON_EDGES = [
    (LM.L_SHOULDER, LM.R_SHOULDER), (LM.L_HIP, LM.R_HIP),
    (LM.L_SHOULDER, LM.L_HIP), (LM.R_SHOULDER, LM.R_HIP),
    (LM.L_SHOULDER, LM.L_ELBOW), (LM.L_ELBOW, LM.L_WRIST),
    (LM.R_SHOULDER, LM.R_ELBOW), (LM.R_ELBOW, LM.R_WRIST),
    (LM.L_HIP, LM.L_KNEE), (LM.L_KNEE, LM.L_ANKLE),
    (LM.R_HIP, LM.R_KNEE), (LM.R_KNEE, LM.R_ANKLE),
    (LM.L_ANKLE, LM.L_HEEL), (LM.L_HEEL, LM.L_FOOT), (LM.L_ANKLE, LM.L_FOOT),
    (LM.R_ANKLE, LM.R_HEEL), (LM.R_HEEL, LM.R_FOOT), (LM.R_ANKLE, LM.R_FOOT),
]

# Proporção antropométrica (Winter, 2009): coxa (0.245 H) + perna (0.246 H)
LEG_LENGTH_RATIO = 0.491


# ---------------------------------------------------------------------------
# Parâmetros de processamento
# ---------------------------------------------------------------------------
@dataclass
class ProcessingConfig:
    pose_backend: str = "mediapipe"      # "mediapipe" | "yolo" (YOLOv8-Pose)
    model_variant: str = "full"          # "lite" | "full" | "heavy"
    min_visibility: float = 0.5          # abaixo disso o ponto é tratado como ausente
    filter_cutoff_hz: float = 7.0        # corte do Butterworth passa-baixa
    filter_order: int = 4
    max_gap_s: float = 0.25              # lacunas maiores não são interpoladas
    min_step_time_s: float = 0.22        # ~270 spm (limite físico superior)
    runner_height_cm: Optional[float] = None  # habilita conversão px -> cm
    require_running: bool = True         # sem corrida detectada => métricas não são reportadas
    draw_angles: bool = True
    export_h264: bool = True             # re-encode p/ reprodução no navegador


# ---------------------------------------------------------------------------
# Faixas de referência
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceRange:
    """Faixa ideal [low, high] + limites de alerta opcionais.

    - Dentro de [low, high]                      -> "ok"
    - Fora da faixa, mas dentro de [warn_low, warn_high] -> "atenção"
    - Fora de [warn_low, warn_high]              -> "risco"
    """
    low: float
    high: float
    unit: str
    warn_low: Optional[float] = None
    warn_high: Optional[float] = None
    source: str = ""

    def classify(self, value: float) -> str:
        if value is None:
            return "indisponível"
        if self.low <= value <= self.high:
            return "ok"
        wl = self.warn_low if self.warn_low is not None else float("-inf")
        wh = self.warn_high if self.warn_high is not None else float("inf")
        if wl <= value <= wh:
            return "atenção"
        return "risco"


REFERENCES: dict[str, ReferenceRange] = {
    "cadence_spm": ReferenceRange(
        170, 180, "spm", warn_low=160, warn_high=200,
        source="Heiderscheit 2011; Souza 2016"),
    "trunk_lean_deg": ReferenceRange(
        5, 10, "°", warn_low=2, warn_high=15,
        source="Folland 2017; Teng & Powers 2014"),
    "knee_flexion_ic_deg": ReferenceRange(
        15, 25, "°", warn_low=10, warn_high=30,
        source="Souza 2016 (contato inicial)"),
    "knee_flexion_midstance_deg": ReferenceRange(
        35, 50, "°", warn_low=30, warn_high=55,
        source="Novacheck 1998 (pico de apoio)"),
    "knee_flexion_swing_deg": ReferenceRange(
        90, 130, "°", warn_low=75, warn_high=140,
        source="Novacheck 1998 (dependente da velocidade)"),
    "overstride_cm": ReferenceRange(
        0, 10, "cm", warn_low=-5, warn_high=20,
        source="Heurística clínica: tornozelo próximo à projeção do quadril"),
    "overstride_pct_leg": ReferenceRange(
        0, 12, "% perna", warn_low=-5, warn_high=25,
        source="Heurística clínica (normalizado pelo comprimento da perna)"),
    "shank_angle_ic_deg": ReferenceRange(
        -2, 7, "°", warn_low=-6, warn_high=12,
        source="Souza 2016 (ângulo da tíbia no contato)"),
    "vertical_oscillation_cm": ReferenceRange(
        5, 10, "cm", warn_low=3, warn_high=12,
        source="Folland 2017; Moore 2016"),
    "vertical_oscillation_pct_leg": ReferenceRange(
        6, 12, "% perna", warn_low=4, warn_high=15,
        source="Normalização pelo comprimento da perna"),
    "knee_valgus_deg": ReferenceRange(
        -5, 8, "°", warn_low=-10, warn_high=13,
        source="Dingenen 2018/2019 (FPPA em corrida)"),
    "pelvic_drop_deg": ReferenceRange(
        0, 5, "°", warn_low=-2, warn_high=8,
        source="Bramah 2018 (queda pélvica contralateral)"),
}


# Textos de interpretação para o relatório
INTERPRETATION = {
    "cadence_spm": {
        "low": "Cadência baixa: associada a passadas longas, maior impacto e carga "
               "em joelho/quadril. Aumentar 5–10% é uma intervenção bem documentada.",
        "high": "Cadência muito alta: verifique se não há passadas excessivamente curtas "
                "ou erro de detecção (vídeo em alta velocidade/sprint).",
    },
    "trunk_lean_deg": {
        "low": "Tronco muito vertical ou inclinado para trás: tende a favorecer "
               "aterrissagem à frente do corpo (overstriding) e frenagem.",
        "high": "Inclinação excessiva do tronco: aumenta a demanda sobre extensores "
                "de quadril/lombar; pode indicar fadiga ou pouca mobilidade de quadril.",
    },
    "knee_flexion_ic_deg": {
        "low": "Joelho muito estendido no contato: menor absorção de impacto, "
               "comum junto com overstriding (risco p/ dor anterior do joelho, tíbia).",
        "high": "Flexão elevada no contato: pode aumentar a demanda do quadríceps "
                "('running sentado'); avaliar força de quadríceps/glúteos.",
    },
    "knee_flexion_midstance_deg": {
        "low": "Pouca flexão no apoio: perna 'rígida', maior transmissão de impacto.",
        "high": "Flexão excessiva no apoio: alta carga patelofemoral; avaliar força "
                "de quadríceps.",
    },
    "knee_flexion_swing_deg": {
        "low": "Pouca flexão no balanço: alavanca longa na recuperação da perna, "
               "menor eficiência (comum em ritmos lentos).",
        "high": "Flexão de balanço muito alta: normal em velocidades altas; em "
                "ritmos moderados pode indicar recuperação exagerada.",
    },
    "overstride_cm": {
        "low": "Pé aterrissando atrás do quadril: incomum; verifique a detecção.",
        "high": "Overstriding: pé aterrissa muito à frente do centro de massa, "
                "gerando força de frenagem e maior carga tibial/joelho.",
    },
    "overstride_pct_leg": {
        "low": "Pé aterrissando atrás do quadril: incomum; verifique a detecção.",
        "high": "Overstriding: pé aterrissa muito à frente do centro de massa.",
    },
    "shank_angle_ic_deg": {
        "low": "Tíbia inclinada para trás no contato: aterrissagem sob/atrás do corpo.",
        "high": "Tíbia muito inclinada à frente no contato: sinal clássico de "
                "overstriding/aterrissagem de calcanhar com frenagem.",
    },
    "vertical_oscillation_cm": {
        "low": "Oscilação vertical muito baixa: pode indicar passada 'arrastada'.",
        "high": "Oscilação vertical alta: energia gasta subindo/descendo; "
                "associada a pior economia de corrida.",
    },
    "vertical_oscillation_pct_leg": {
        "low": "Oscilação vertical muito baixa.",
        "high": "Oscilação vertical alta para o comprimento da perna.",
    },
    "knee_valgus_deg": {
        "low": "Varo dinâmico (joelho para fora): avaliar sobrecarga lateral "
               "(trato iliotibial).",
        "high": "Valgo dinâmico: joelho colapsa medialmente no apoio. Associado a "
                "dor patelofemoral e síndrome do trato iliotibial; fortalecer "
                "abdutores/rotadores externos de quadril.",
    },
    "pelvic_drop_deg": {
        "low": "Elevação da pelve contralateral: verifique o alinhamento da câmera.",
        "high": "Queda pélvica contralateral (Trendelenburg dinâmico): fraqueza de "
                "glúteo médio; associada a lesões de joelho e quadril.",
    },
}

METRIC_LABELS = {
    "cadence_spm": "Cadência",
    "trunk_lean_deg": "Inclinação do tronco",
    "knee_flexion_ic_deg": "Flexão do joelho – contato inicial",
    "knee_flexion_midstance_deg": "Flexão do joelho – pico no apoio",
    "knee_flexion_swing_deg": "Flexão do joelho – pico no balanço",
    "overstride_cm": "Overstriding (distância quadril–tornozelo)",
    "overstride_pct_leg": "Overstriding (% do comprimento da perna)",
    "shank_angle_ic_deg": "Ângulo da tíbia no contato",
    "vertical_oscillation_cm": "Oscilação vertical",
    "vertical_oscillation_pct_leg": "Oscilação vertical (% perna)",
    "knee_valgus_deg": "Valgo dinâmico (FPPA)",
    "pelvic_drop_deg": "Queda pélvica contralateral",
}
