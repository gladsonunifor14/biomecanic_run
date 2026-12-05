"""
Funções geométricas vetorizadas (NumPy) para cálculo de ângulos articulares 2D.

Convenção de coordenadas: pixels da imagem, origem no canto superior esquerdo,
eixo x para a direita e eixo y PARA BAIXO. Todas as funções aceitam arrays de
shape (..., 2), permitindo calcular uma série temporal inteira de uma só vez.
"""
from __future__ import annotations

import numpy as np


def _as2d(p) -> np.ndarray:
    return np.asarray(p, dtype=float)


def angle_between(v1, v2) -> np.ndarray:
    """Ângulo (graus, 0–180) entre dois vetores (..., 2). NaN-safe."""
    v1, v2 = _as2d(v1), _as2d(v2)
    dot = np.sum(v1 * v2, axis=-1)
    norm = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def joint_angle(a, b, c) -> np.ndarray:
    """Ângulo interno no vértice ``b`` formado pelos segmentos b->a e b->c (graus)."""
    a, b, c = _as2d(a), _as2d(b), _as2d(c)
    return angle_between(a - b, c - b)


def knee_flexion(hip, knee, ankle) -> np.ndarray:
    """Flexão do joelho em convenção clínica: 0° = extensão total.

    flexão = 180° − ângulo interno(quadril, joelho, tornozelo)
    """
    return 180.0 - joint_angle(hip, knee, ankle)


def segment_angle_from_vertical(proximal, distal, forward_sign: float = 1.0) -> np.ndarray:
    """Ângulo assinado (graus) do segmento distal->proximal em relação à vertical.

    Positivo quando a extremidade *proximal* (superior) está à frente da distal,
    considerando ``forward_sign`` (+1 se o corredor se move para +x na imagem,
    −1 se para −x).  Ex.: tronco (quadril->ombro) inclinado à frente => positivo.
    """
    proximal, distal = _as2d(proximal), _as2d(distal)
    v = proximal - distal
    dx = v[..., 0] * forward_sign
    dy = -v[..., 1]  # inverte y: "para cima" passa a ser positivo
    return np.degrees(np.arctan2(dx, dy))


def shank_angle(knee, ankle, forward_sign: float = 1.0) -> np.ndarray:
    """Ângulo da tíbia em relação à vertical.

    Positivo quando o TORNOZELO está à frente do joelho (tíbia "deitada" para
    frente no contato = sinal de overstriding).
    """
    knee, ankle = _as2d(knee), _as2d(ankle)
    v = ankle - knee
    dx = v[..., 0] * forward_sign
    dy = v[..., 1]  # tornozelo abaixo do joelho => dy > 0
    return np.degrees(np.arctan2(dx, dy))


def line_tilt_deg(p_left, p_right) -> np.ndarray:
    """Inclinação (graus) da linha p_left -> p_right em relação à horizontal.

    Positivo quando ``p_right`` está mais BAIXO que ``p_left`` na imagem.
    """
    p_left, p_right = _as2d(p_left), _as2d(p_right)
    v = p_right - p_left
    return np.degrees(np.arctan2(v[..., 1], np.abs(v[..., 0]) + 1e-9))


def frontal_plane_projection_angle(hip, knee, ankle, midline_x) -> np.ndarray:
    """FPPA assinado (graus) — vista posterior/frontal.

    Magnitude = 180° − ângulo interno(quadril, joelho, tornozelo), ou seja, o
    desvio do joelho em relação à linha reta quadril–tornozelo.

    Sinal: **positivo = valgo** (joelho deslocado em direção à linha média do
    corpo), negativo = varo. ``midline_x`` é a coordenada x da linha média
    (ponto médio entre os quadris), por frame.
    """
    hip, knee, ankle = _as2d(hip), _as2d(knee), _as2d(ankle)
    midline_x = np.asarray(midline_x, dtype=float)

    magnitude = 180.0 - joint_angle(hip, knee, ankle)

    # Projeção do joelho sobre a reta quadril–tornozelo
    d = ankle - hip
    t = np.sum((knee - hip) * d, axis=-1) / (np.sum(d * d, axis=-1) + 1e-9)
    proj = hip + t[..., None] * d
    offset_x = knee[..., 0] - proj[..., 0]
    medial_dir = np.sign(midline_x - hip[..., 0])  # direção da linha média
    sign = np.sign(offset_x * medial_dir)
    sign = np.where(sign == 0, 1.0, sign)
    return magnitude * sign


def midpoint(a, b) -> np.ndarray:
    return (_as2d(a) + _as2d(b)) / 2.0
