"""Gráficos (matplotlib) das séries temporais e dos ciclos normalizados."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import REFERENCES  # noqa: E402
from .metrics import AnalysisResult  # noqa: E402

COL = {"L": "#1f77b4", "R": "#d62728"}
NAME = {"L": "Esquerdo", "R": "Direito"}


def _band(ax, key, orientation="h"):
    ref = REFERENCES.get(key)
    if ref:
        ax.axhspan(ref.low, ref.high, color="#2ca02c", alpha=0.12, label="Faixa de referência")


def _events(ax, res: AnalysisResult, kind: str):
    t = res.timeseries["time_s"].to_numpy()
    for s, frames in res.events.get(kind, {}).items():
        for i, f in enumerate(frames):
            ax.axvline(t[f], color=COL[s], ls=":", lw=0.8, alpha=0.6,
                       label=f"{kind.upper()} {NAME[s]}" if i == 0 else None)


def plot_timeseries(res: AnalysisResult) -> plt.Figure:
    ts = res.timeseries
    t = ts["time_s"]
    if res.view == "lateral":
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        ax = axes[0]
        for s in "LR":
            ax.plot(t, ts[f"knee_flexion_{s}_deg"], color=COL[s], label=f"Joelho {NAME[s]}")
        _events(ax, res, "ic")
        ax.set_ylabel("Flexão do joelho (°)")
        ax.set_title("Flexão do joelho (linhas pontilhadas = contato inicial)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)

        ax = axes[1]
        ax.plot(t, ts["trunk_lean_deg"], color="#2ca02c", label="Tronco")
        _band(ax, "trunk_lean_deg")
        ax.set_ylabel("Inclinação (°)")
        ax.set_title("Inclinação do tronco em relação à vertical (+ = à frente)")
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[2]
        y = ts["pelvis_y"].to_numpy()
        ppc = res.meta.get("px_per_cm")
        if ppc:
            y_plot, unit = -(y - np.nanmean(y)) / ppc, "cm"
        else:
            y_plot, unit = -(y - np.nanmean(y)), "px"
        ax.plot(t, y_plot, color="#9467bd")
        _events(ax, res, "ic")
        ax.set_ylabel(f"Altura da pelve ({unit})")
        ax.set_title("Oscilação vertical do centro de massa (pelve)")
    else:
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        ax = axes[0]
        for s in "LR":
            ax.plot(t, ts[f"fppa_{s}_deg"], color=COL[s], label=f"FPPA {NAME[s]}")
        _band(ax, "knee_valgus_deg")
        _events(ax, res, "midstance")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("FPPA (°)  + valgo / − varo")
        ax.set_title("Valgo dinâmico do joelho (pontilhado = apoio médio)")
        ax.legend(loc="upper right", fontsize=8, ncol=2)

        ax = axes[1]
        for s in "LR":
            ax.plot(t, ts[f"pelvic_drop_stance_{s}_deg"], color=COL[s],
                    label=f"Apoio {NAME[s]}")
        _band(ax, "pelvic_drop_deg")
        ax.set_ylabel("Inclinação pélvica (°)")
        ax.set_title("Queda pélvica contralateral (+ = quadril oposto mais baixo)")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Tempo (s)")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cycles(res: AnalysisResult) -> plt.Figure:
    """Curvas normalizadas por ciclo (0–100 %) – média ± desvio-padrão."""
    keys = ([("knee_flexion_L", "Joelho E"), ("knee_flexion_R", "Joelho D")]
            if res.view == "lateral" else [("fppa_L", "FPPA E"), ("fppa_R", "FPPA D")])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.linspace(0, 100, 101)
    plotted = False
    for (k, label), c in zip(keys, (COL["L"], COL["R"])):
        cyc = res.cycles.get(k)
        if cyc is None or len(cyc) == 0:
            continue
        m, sd = cyc.mean(axis=0), cyc.std(axis=0)
        ax.plot(x, m, color=c, lw=2, label=f"{label} (n={len(cyc)})")
        ax.fill_between(x, m - sd, m + sd, color=c, alpha=0.2)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "Ciclos insuficientes", ha="center", transform=ax.transAxes)
    if res.view == "lateral":
        ax.set_title("Flexão do joelho ao longo do ciclo da passada (0 % = contato inicial)")
        ax.set_ylabel("Flexão (°)")
    else:
        ax.set_title("FPPA ao longo do ciclo (0 % = apoio médio)")
        ax.set_ylabel("FPPA (°)")
    ax.set_xlabel("% do ciclo da passada")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def save_figures(res: AnalysisResult, out_dir: str | Path, stem: str) -> list[Path]:
    out_dir = Path(out_dir)
    paths = []
    for name, fn in (("series", plot_timeseries), ("ciclos", plot_cycles)):
        fig = fn(res)
        p = out_dir / f"{stem}_{name}.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths
