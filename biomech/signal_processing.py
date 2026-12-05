"""
Pré-processamento das trajetórias dos landmarks e detecção de eventos da passada.

Pipeline:
  1. Pontos com baixa visibilidade -> NaN
  2. Interpolação de lacunas curtas (<= max_gap_s)
  3. Filtro Butterworth passa-baixa de fase zero (filtfilt), padrão em biomecânica
  4. Detecção de eventos (contato inicial, apoio médio) com scipy.signal.find_peaks
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


# ---------------------------------------------------------------------------
# Limpeza e filtragem
# ---------------------------------------------------------------------------
def mask_low_visibility(landmarks: np.ndarray, min_visibility: float) -> np.ndarray:
    """Substitui x,y,z por NaN quando visibility < limiar. Shape (T, 33, 4)."""
    out = landmarks.copy()
    low = out[..., 3] < min_visibility
    out[low, :3] = np.nan
    return out


def interpolate_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpola linearmente lacunas de NaN de até ``max_gap`` amostras (1D)."""
    x = np.asarray(x, dtype=float).copy()
    n = len(x)
    isnan = np.isnan(x)
    if isnan.all() or not isnan.any():
        return x
    idx = np.arange(n)
    valid = ~isnan
    filled = np.interp(idx, idx[valid], x[valid])

    # Mantém NaN em lacunas longas e nas extremidades sem dados
    i = 0
    while i < n:
        if isnan[i]:
            j = i
            while j < n and isnan[j]:
                j += 1
            gap = j - i
            at_edge = i == 0 or j == n
            if gap <= max_gap and not at_edge:
                x[i:j] = filled[i:j]
            i = j
        else:
            i += 1
    return x


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    """Butterworth passa-baixa de fase zero aplicado aos trechos contínuos sem NaN."""
    x = np.asarray(x, dtype=float)
    out = x.copy()
    nyq = fs / 2.0
    wn = min(cutoff / nyq, 0.99)
    b, a = butter(order, wn, btype="low")
    padlen = 3 * max(len(a), len(b))

    valid = ~np.isnan(x)
    # Processa cada segmento contíguo de amostras válidas separadamente
    edges = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s > padlen:
            out[s:e] = filtfilt(b, a, x[s:e])
    return out


def clean_landmarks(landmarks: np.ndarray, fps: float, min_visibility: float,
                    cutoff_hz: float, order: int, max_gap_s: float) -> np.ndarray:
    """Aplica máscara + interpolação + filtro em todas as coordenadas (T, 33, 4)."""
    lm = mask_low_visibility(landmarks, min_visibility)
    max_gap = max(1, int(round(max_gap_s * fps)))
    T, J, _ = lm.shape
    for j in range(J):
        for c in range(3):
            series = interpolate_gaps(lm[:, j, c], max_gap)
            lm[:, j, c] = lowpass(series, fps, cutoff_hz, order)
    return lm


# ---------------------------------------------------------------------------
# Eventos da passada
# ---------------------------------------------------------------------------
def _peaks(signal: np.ndarray, min_distance: int, prominence_frac: float = 0.15) -> np.ndarray:
    s = np.asarray(signal, dtype=float)
    if np.all(np.isnan(s)):
        return np.array([], dtype=int)
    filled = np.where(np.isnan(s), np.nanmedian(s), s)
    rng = np.nanpercentile(s, 95) - np.nanpercentile(s, 5)
    prom = max(rng * prominence_frac, 1e-6)
    peaks, _ = find_peaks(filled, distance=max(1, min_distance), prominence=prom)
    return peaks[~np.isnan(s[peaks])]


def detect_initial_contacts_lateral(heel_x, pelvis_x, forward_sign: float,
                                    fps: float, min_step_time_s: float) -> np.ndarray:
    """Contato inicial (foot strike) pelo método de Zeni et al. (2008).

    O contato inicial coincide com o instante em que o calcanhar está na posição
    mais ANTERIOR em relação à pelve: picos de  sign * (heel_x − pelvis_x).
    Funciona tanto em esteira (câmera fixa) quanto em pista (corredor se
    deslocando), pois usa a posição relativa à pelve.
    """
    rel = forward_sign * (np.asarray(heel_x) - np.asarray(pelvis_x))
    # O mesmo pé toca o solo a cada passada (= 2 passos)
    min_dist = int(2 * min_step_time_s * fps)
    return _peaks(rel, min_dist)


def detect_toe_offs_lateral(toe_x, pelvis_x, forward_sign: float,
                            fps: float, min_step_time_s: float) -> np.ndarray:
    """Retirada do pé (toe-off): posição mais POSTERIOR da ponta do pé (Zeni 2008)."""
    rel = -forward_sign * (np.asarray(toe_x) - np.asarray(pelvis_x))
    return _peaks(rel, int(2 * min_step_time_s * fps))


def detect_midstance_posterior(ankle_y, other_ankle_y, fps: float,
                               min_step_time_s: float, thresh_frac: float = 0.25) -> np.ndarray:
    """Apoio médio na vista posterior.

    Durante o apoio, o tornozelo deste pé fica MAIS BAIXO na imagem (maior y)
    que o contralateral, que está em balanço. Definimos d = y_pé − y_outro:
    cada trecho contínuo com d acima de ``thresh_frac`` da amplitude é um
    período de apoio, e o apoio médio é o centro desse trecho. Usar o centro
    da região (em vez do pico) é robusto ao "platô" do pé apoiado no solo.
    """
    d = np.asarray(ankle_y, dtype=float) - np.asarray(other_ankle_y, dtype=float)
    if np.isfinite(d).sum() < 3:
        return np.array([], dtype=int)
    hi = np.nanpercentile(d, 95)
    lo = np.nanpercentile(d, 5)
    thr = lo + (hi - lo) * (0.5 + thresh_frac) if hi > 0 > lo else hi * thresh_frac
    stance = np.nan_to_num(d, nan=-np.inf) > thr
    edges = np.diff(np.concatenate([[0], stance.astype(int), [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    min_len = max(2, int(0.04 * fps))
    mids = [int((s + e - 1) // 2) for s, e in zip(starts, ends)
            if e - s >= min_len and s > 0 and e < len(d)]  # ignora apoios cortados
    # garante espaçamento mínimo de uma passada entre apoios do mesmo pé
    out, min_gap = [], int(2 * min_step_time_s * fps)
    for m in mids:
        if not out or m - out[-1] >= min_gap:
            out.append(m)
    return np.array(out, dtype=int)


def step_frequency_fft(signal: np.ndarray, fps: float,
                       fmin: float = 2.0, fmax: float = 4.5) -> float | None:
    """Frequência de passo (Hz) pela FFT do sinal vertical da pelve.

    A pelve oscila uma vez por PASSO, logo a frequência dominante em
    [2.0, 4.5] Hz (120–270 spm) é a frequência de passos. Usado como
    fallback/validação da cadência por eventos.
    """
    s = np.asarray(signal, dtype=float)
    s = s[~np.isnan(s)]
    if len(s) < fps * 2:  # precisa de ao menos ~2 s
        return None
    s = s - s.mean()
    s = s * np.hanning(len(s))
    n = int(2 ** np.ceil(np.log2(len(s) * 4)))  # zero-padding p/ resolução
    spec = np.abs(np.fft.rfft(s, n))
    freqs = np.fft.rfftfreq(n, 1.0 / fps)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return None
    return float(freqs[band][np.argmax(spec[band])])


def cadence_from_events(event_frames_per_foot: list[np.ndarray], fps: float,
                        min_step_time_s: float) -> tuple[float | None, list[float]]:
    """Cadência (spm) a partir dos eventos de ambos os pés.

    Junta os eventos de todos os pés, ordena e calcula o tempo entre passos
    consecutivos. Intervalos absurdos (pé não detectado) são descartados pela
    mediana. Retorna (cadência, lista de tempos de passo em s).
    """
    all_ev = np.sort(np.concatenate([np.asarray(e) for e in event_frames_per_foot if len(e)]
                                    or [np.array([])]))
    if len(all_ev) < 3:
        return None, []
    step_times = np.diff(all_ev) / fps
    step_times = step_times[step_times >= min_step_time_s]
    if len(step_times) < 2:
        return None, []
    med = np.median(step_times)
    good = step_times[(step_times > 0.6 * med) & (step_times < 1.5 * med)]
    if len(good) < 2:
        return None, []
    return float(60.0 / np.mean(good)), good.tolist()
