"""Relatório automatizado: compara as métricas com faixas de referência."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from .config import INTERPRETATION, METRIC_LABELS, REFERENCES
from .metrics import AnalysisResult

STATUS_ICON = {"ok": "✅", "atenção": "⚠️", "risco": "🔴", "indisponível": "–"}


@dataclass
class MetricFinding:
    key: str
    label: str
    value: Optional[float]
    unit: str
    reference: str
    status: str
    message: str
    source: str


def evaluate(result: AnalysisResult) -> list[MetricFinding]:
    findings = []
    if not result.metrics_valid:
        return findings
    for key, value in result.summary.items():
        ref = REFERENCES.get(key)
        if ref is None:
            continue
        status = ref.classify(value)
        if status == "ok":
            msg = "Dentro da faixa de referência."
        elif status == "indisponível":
            msg = ("Não foi possível calcular (informe a altura do corredor para "
                   "valores em cm)." if key.endswith("_cm") else "Não foi possível calcular.")
        else:
            direction = "low" if value < ref.low else "high"
            msg = INTERPRETATION.get(key, {}).get(direction, "Fora da faixa de referência.")
        findings.append(MetricFinding(
            key=key, label=METRIC_LABELS.get(key, key), value=value, unit=ref.unit,
            reference=f"{ref.low:g} – {ref.high:g} {ref.unit}", status=status,
            message=msg, source=ref.source))
    return findings


GAIT_ICON = {"corrida": "✅", "duvidoso": "⚠️", "caminhada": "⚠️",
             "sem_corrida": "⛔", "insuficiente": "⛔"}


def gait_check_lines(result: AnalysisResult) -> list[str]:
    """Bloco do relatório com o resultado da verificação de corrida."""
    g = result.gait
    if g is None:
        return []
    out = [f"> {GAIT_ICON[g.status]} **{g.message}**"
           + (f" (confiança {g.confidence:.0%})" if g.status in ("corrida", "duvidoso") else "")]
    for r in g.reasons:
        out.append(f"> - {r}")
    out.append("")
    return out


def _asymmetry_notes(result: AnalysisResult) -> list[str]:
    notes = []
    ps = result.per_side
    keys = ("knee_valgus_deg", "pelvic_drop_deg") if result.view == "posterior" else ()
    for k in keys:
        l, r = ps.get("L", {}).get(k), ps.get("R", {}).get(k)
        if l is not None and r is not None and abs(l - r) > 4:
            worse = "esquerdo" if l > r else "direito"
            notes.append(f"Assimetria em {METRIC_LABELS[k].lower()}: E={l:.1f}° vs "
                         f"D={r:.1f}° (lado {worse} pior).")
    return notes


def build_markdown(result: AnalysisResult, findings: list[MetricFinding] | None = None) -> str:
    findings = findings or evaluate(result)
    m = result.meta
    lines = [
        f"# Relatório de Biomecânica da Corrida – vista {result.view}",
        "",
        *gait_check_lines(result),
        f"- Duração analisada: {result.n_frames / result.fps:.1f} s "
        f"({result.n_frames} frames @ {result.fps:.0f} fps)",
        f"- Estimador de pose: {m.get('pose_backend', '-')}",
        f"- Taxa de detecção do corredor: {m.get('detection_rate', 0):.0%}",
    ]
    if result.metrics_valid:
        lines.append(f"- Método da cadência: {m.get('cadence_method', '-')}")
    if result.view == "lateral":
        lado = {"L": "esquerdo", "R": "direito"}.get(m.get("reference_side"), "?")
        lines.append(f"- Lado de referência (mais próximo da câmera): {lado}")
        if m.get("foot_landmarks") is False:
            lines.append("- ℹ️ Sem calcanhar/ponta do pé (YOLOv8-Pose): eventos de contato "
                         "estimados pelo tornozelo.")
        if not m.get("px_per_cm"):
            lines.append("- ⚠️ Altura não informada: distâncias reportadas apenas em % da perna.")
    if not result.metrics_valid:
        lines += ["", "## Métricas não calculadas", "",
                  "Como não foi detectada corrida no vídeo, as métricas biomecânicas não "
                  "foram reportadas (seriam valores sem significado).", "",
                  "Verifique se o vídeo mostra alguém correndo de corpo inteiro por pelo "
                  "menos alguns segundos, com a câmera na vista escolhida "
                  f"({result.view})."]
        return "\n".join(lines)
    lines += ["", "## Resumo das métricas", "",
              "| | Métrica | Valor | Referência | Status |",
              "|---|---|---|---|---|"]
    for f in findings:
        v = "–" if f.value is None else f"{f.value:.1f} {f.unit}"
        lines.append(f"| {STATUS_ICON[f.status]} | {f.label} | {v} | {f.reference} | {f.status} |")

    issues = [f for f in findings if f.status in ("atenção", "risco")]
    lines += ["", "## Pontos de atenção e possíveis riscos", ""]
    if issues:
        for f in sorted(issues, key=lambda x: x.status != "risco"):
            lines.append(f"- {STATUS_ICON[f.status]} **{f.label}** ({f.value:.1f} {f.unit}): {f.message}")
    else:
        lines.append("- Nenhuma métrica fora das faixas de referência. 👏")
    for n in _asymmetry_notes(result):
        lines.append(f"- ⚖️ {n}")

    lines += ["", "## Valores por lado", "", "| Métrica | Esquerdo | Direito |", "|---|---|---|"]
    keys = sorted({k for s in result.per_side.values() for k in s if k in METRIC_LABELS})
    for k in keys:
        def fmt(s):
            v = result.per_side.get(s, {}).get(k)
            return "–" if v is None else f"{v:.1f}"
        lines.append(f"| {METRIC_LABELS[k]} | {fmt('L')} | {fmt('R')} |")

    lines += ["", "## Fontes das faixas de referência", ""]
    for f in findings:
        lines.append(f"- {f.label}: {f.source}")
    lines += ["", "> **Aviso:** análise 2D por vídeo é uma ferramenta de triagem. Erros de "
              "perspectiva, enquadramento, roupas e velocidade afetam os valores. "
              "Achados devem ser confirmados por um profissional de saúde/treinador."]
    return "\n".join(lines)


def findings_as_dicts(findings: list[MetricFinding]) -> list[dict]:
    return [asdict(f) for f in findings]
