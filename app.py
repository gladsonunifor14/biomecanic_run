"""
Interface Streamlit.

    streamlit run app.py
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from biomech import ProcessingConfig, VideoAnalyzer
from biomech.report import STATUS_ICON, build_markdown, evaluate
from biomech.visualization import plot_cycles, plot_timeseries

st.set_page_config(page_title="Biomecânica da Corrida", page_icon="🏃", layout="wide")
st.title("🏃 Análise Biomecânica da Corrida por Vídeo")

with st.sidebar:
    st.header("Configuração")
    view = st.radio("Vista da filmagem", ["lateral", "posterior"],
                    format_func=lambda v: {"lateral": "Lateral (perfil)",
                                           "posterior": "Posterior (de costas)"}[v])
    height = st.number_input("Altura do corredor (cm) – p/ métricas em cm", 0, 230, 175,
                             help="0 = não informar (distâncias em % do comprimento da perna)")
    backend = st.radio("Estimador de pose", ["mediapipe", "yolo"],
                       format_func=lambda b: {"mediapipe": "MediaPipe (33 pontos)",
                                              "yolo": "YOLOv8-Pose (17 pontos COCO)"}[b],
                       help="YOLOv8 lida melhor com várias pessoas no quadro; não estima "
                            "calcanhar/ponta do pé (o tornozelo é usado nos eventos).")
    model = st.selectbox("Modelo de pose", ["lite", "full", "heavy"], index=1,
                         format_func=lambda m: m if backend == "mediapipe" else
                         {"lite": "lite (yolov8n)", "full": "full (yolov8m)",
                          "heavy": "heavy (yolov8x)"}[m],
                         help="heavy = mais preciso e mais lento")
    cutoff = st.slider("Filtro passa-baixa (Hz)", 3.0, 12.0, 7.0, 0.5)
    min_vis = st.slider("Visibilidade mínima do landmark", 0.1, 0.9, 0.5, 0.05)
    st.markdown("---")
    st.caption("Dicas de filmagem: câmera fixa na altura do quadril, corredor ocupando "
               "≥ 50 % da altura do quadro, ≥ 60 fps, 10–20 s de corrida estável "
               "(ideal em esteira).")

uploaded = st.file_uploader("Envie o vídeo (mp4, mov, avi)", type=["mp4", "mov", "avi", "m4v"])

if uploaded and st.button("▶️ Analisar", type="primary"):
    work = Path(tempfile.mkdtemp(prefix="biomech_"))
    src = work / uploaded.name
    src.write_bytes(uploaded.getbuffer())

    cfg = ProcessingConfig(pose_backend=backend, model_variant=model, runner_height_cm=height or None,
                           filter_cutoff_hz=cutoff, min_visibility=min_vis)
    bar = st.progress(0.0, "Iniciando…")
    try:
        out = VideoAnalyzer(view, cfg).run(src, work / "out",
                                           progress=lambda f, m: bar.progress(min(f, 1.0), m))
    except Exception as e:  # mostra o erro de forma amigável
        st.error(f"Falha na análise: {e}")
        st.stop()
    st.session_state["out"] = out

out = st.session_state.get("out")
if out:
    res = out.result
    findings = evaluate(res)

    # Verificação: o vídeo mostra alguém correndo?
    g = res.gait
    if g is not None:
        detail = "\n".join(f"- {r}" for r in g.reasons)
        if not res.metrics_valid:
            st.error(f"⛔ **{g.message}.** As métricas não foram calculadas.\n\n{detail}")
        elif g.status in ("caminhada", "duvidoso"):
            st.warning(f"⚠️ **{g.message}.**\n\n{detail}")
        else:
            st.success(f"✅ {g.message} (confiança {g.confidence:.0%}, "
                       f"~{g.cadence_estimate_spm:.0f} spm)")

    col_v, col_m = st.columns([3, 2])
    with col_v:
        st.subheader("Vídeo processado")
        video_bytes = out.video_path.read_bytes()
        st.video(video_bytes)
        st.download_button("⬇️ Baixar vídeo", video_bytes, file_name=out.video_path.name,
                           mime="video/mp4")
    with col_m:
        st.subheader("Métricas")
        if not res.metrics_valid:
            st.info("Sem métricas: nenhuma corrida detectada.")
        cards = [f for f in findings if f.value is not None]
        for i in range(0, len(cards), 2):
            cols = st.columns(2)
            for c, f in zip(cols, cards[i:i + 2]):
                c.metric(f"{STATUS_ICON[f.status]} {f.label}", f"{f.value:.1f} {f.unit}",
                         help=f"Referência: {f.reference}", delta=None)

    st.subheader("Gráficos")
    t1, t2 = st.tabs(["Séries temporais", "Ciclo normalizado"])
    t1.pyplot(plot_timeseries(res))
    if res.metrics_valid:
        t2.pyplot(plot_cycles(res))
    else:
        t2.info("Sem ciclos de passada: nenhuma corrida detectada.")

    st.subheader("Relatório")
    md = build_markdown(res, findings)
    st.markdown(md)

    st.subheader("Downloads")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Relatório (.md)", md, file_name="relatorio.md")
    c2.download_button("Séries temporais (.csv)", out.csv_path.read_bytes(),
                       file_name=out.csv_path.name)
    c3.download_button("Métricas (.json)", out.json_path.read_bytes(),
                       file_name=out.json_path.name)

    with st.expander("Dados brutos por frame"):
        st.dataframe(pd.read_csv(out.csv_path), width="stretch")
