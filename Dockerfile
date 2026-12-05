# Imagem de produção do app Streamlit (MediaPipe, CPU).
# Build:  docker build -t biomecanic-run .
# Run:    docker run -p 8501:8501 biomecanic-run
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8501

# libegl1/libgles2: exigidas pelo MediaPipe Tasks em Linux sem interface gráfica
# libglib2.0-0/libgomp1: dependências de runtime do OpenCV/MediaPipe
# ffmpeg: re-encode do vídeo anotado para H.264 (reprodução no navegador)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libegl1 libgles2 libglib2.0-0 libgomp1 ffmpeg curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependências primeiro (aproveita o cache de camadas do Docker)
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY biomech/ biomech/
COPY app.py run_analysis.py ./
COPY .streamlit/ .streamlit/

# Baixa os modelos do MediaPipe no build: o container sobe pronto, sem
# depender de download na primeira análise (o disco do Render é efêmero).
RUN python -c "from biomech.pose_estimator import ensure_model; \
[ensure_model(v) for v in ('lite', 'full', 'heavy')]"

# Usuário sem privilégios
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/_stcore/health" || exit 1

# O Render define $PORT; localmente usa 8501
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
