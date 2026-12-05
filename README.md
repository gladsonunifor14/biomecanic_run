# 🏃 biomecanic_run — Análise Biomecânica da Corrida por Vídeo

Sistema em Python que estima a pose do corredor (MediaPipe PoseLandmarker ou
YOLOv8-Pose),
calcula métricas biomecânicas frame a frame em vídeos de **vista lateral** e
**vista posterior**, e gera:

1. **Vídeo processado** com esqueleto, ângulos sobre as articulações, marcação
   dos contatos com o solo e um painel com as métricas;
2. **Gráficos** das séries temporais e das curvas normalizadas por ciclo (0–100 %);
3. **Relatório automatizado** comparando os valores com faixas de referência da
   literatura, com status ✅ ok / ⚠️ atenção / 🔴 risco e recomendações.

## Arquitetura

```
biomecanic_run/
├── app.py                    # Interface Streamlit (upload, vídeo, gráficos, relatório)
├── run_analysis.py           # CLI (processamento em lote / sem interface)
├── requirements.txt
├── Dockerfile  .dockerignore  render.yaml  .streamlit/config.toml   # deploy
├── requirements-yolo.txt     # extras para o YOLOv8-Pose (ultralytics/PyTorch)
├── biomech/
│   ├── config.py             # Índices dos landmarks, parâmetros, FAIXAS DE REFERÊNCIA
│   ├── pose_estimator.py     # Interface PoseEstimator + MediaPipe + YOLOv8-Pose
│   ├── geometry.py           # Ângulos 2D vetorizados (joelho, tronco, tíbia, FPPA)
│   ├── gait_check.py         # Verifica se o vídeo tem corrida antes de liberar métricas
│   ├── signal_processing.py  # Interpolação, Butterworth, eventos da passada, cadência/FFT
│   ├── metrics.py            # Métricas por vista -> AnalysisResult
│   ├── video_processor.py    # MÓDULO PRINCIPAL: pipeline 2 passagens + desenho + export
│   ├── visualization.py      # Gráficos matplotlib (séries e ciclos)
│   └── report.py             # Comparação com referências + relatório Markdown
├── models/                   # Modelo .task do MediaPipe (baixado automaticamente)
├── outputs/                  # Resultados da CLI
└── tests/                    # Testes com marcha sintética (sem vídeo)
```

Fluxo de dados:

```
vídeo ──► [1ª passagem] PoseEstimator ──► landmarks brutos (T,33,4)
                                              │
                    máscara de visibilidade ◄─┘
                    interpolação de lacunas
                    Butterworth 4ª ordem (fase zero)
                                              │
                 metrics.analyze(view) ◄──────┘
        eventos (contato / apoio médio) + ângulos + agregados
                                              │
   ┌──────────────────┬───────────────────────┼─────────────────────┐
   ▼                  ▼                       ▼                     ▼
[2ª passagem]    visualization.py        report.py           CSV / JSON / NPZ
vídeo anotado    gráficos PNG            relatório .md
(H.264)
```

## Instalação

Requer Python 3.10+.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

Em servidores Linux sem interface gráfica (Docker, cloud), o MediaPipe precisa
das bibliotecas EGL/GLES do sistema:

```bash
sudo apt-get install -y libegl1 libgles2
```

O modelo `pose_landmarker_{lite|full|heavy}.task` é baixado automaticamente para
`models/` na primeira execução.

Para usar o **YOLOv8-Pose** (opcional; instala o PyTorch). Em máquinas sem GPU,
instale antes o PyTorch para CPU, que é bem menor:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements-yolo.txt
```

Os pesos `yolov8{n|m|x}-pose.pt` também são baixados para `models/` na primeira execução.

## Uso

Interface web:

```bash
streamlit run app.py
```

Linha de comando:

```bash
python run_analysis.py meu_video_lateral.mp4 --view lateral --height 178
```

```bash
python run_analysis.py meu_video_costas.mp4 --view posterior --model heavy
```

Com YOLOv8-Pose (`--model lite|full|heavy` = yolov8n/m/x, ou um arquivo de pesos):

```bash
python run_analysis.py meu_video_lateral.mp4 --backend yolo --model full --height 178
```

```bash
python run_analysis.py meu_video_lateral.mp4 --backend yolo --model yolo11m-pose.pt
```

Saídas em `outputs/`: `*_analise.mp4`, `*_series.png`, `*_ciclos.png`,
`*_relatorio.md`, `*_metrics.json`, `*_timeseries.csv`, `*_landmarks.npz`.

Testes:

```bash
python -m pytest -q
```

## Deploy (Docker / Render)

A imagem (`Dockerfile`) usa Python 3.12, instala as bibliotecas de sistema do
MediaPipe (`libegl1`, `libgles2`) e o `ffmpeg`, e já inclui os modelos
`lite`/`full`/`heavy` do MediaPipe (o container funciona sem internet). Roda como
usuário sem privilégios e responde ao health check em `/_stcore/health`. A imagem
de produção **não** inclui o YOLOv8 (PyTorch deixaria a imagem bem maior).

Rodar localmente:

```bash
docker build -t biomecanic-run .
```

```bash
docker run -p 8501:8501 biomecanic-run
```

Abra http://localhost:8501.

**Render** — o `render.yaml` define um Web Service Docker (plano `standard`,
1 CPU / 2 GB, região `virginia`, a mais próxima do Brasil):

1. No painel do Render: **New → Blueprint** e selecione este repositório.
2. Confirme a criação do serviço `biomecanic-run`; o build leva alguns minutos.
3. Cada push na branch configurada em `branch:` faz um novo deploy.

Observações: o disco do Render é efêmero (os resultados ficam só na sessão do
navegador) e o upload máximo de vídeo é 300 MB (`.streamlit/config.toml`).

## Verificação: o vídeo tem corrida?

Antes de reportar qualquer número, `biomech/gait_check.py` confere se o vídeo
realmente mostra alguém correndo. O sinal usado é a diferença entre os
tornozelos (horizontal na vista lateral, vertical na posterior), normalizada
pelo comprimento da perna, pois na corrida as pernas oscilam em oposição de fase:

| Critério | Regra |
|---|---|
| Dados suficientes | tornozelos visíveis por ≥ 2 s e em ≥ 60 % do vídeo |
| Amplitude | variação ≥ 0,35 perna (lateral) / ≥ 0,12 perna (posterior) |
| Regularidade | autocorrelação no período da passada ≥ 0,3 (≥ 0,5 = confiável) |
| Cadência | ≥ 135 spm; abaixo disso, provável caminhada |

Resultados possíveis: ✅ `corrida`, ⚠️ `duvidoso` (pouco regular), ⚠️ `caminhada`
(métricas mantidas, mas as referências são de corrida), ⛔ `sem_corrida` e
⛔ `insuficiente`. Nos dois últimos, as métricas **não são reportadas**: o
relatório explica o motivo, o vídeo mostra o aviso, a interface exibe um erro e
a CLI termina com código de saída 2. Para calcular mesmo assim, use `--force`
(ou `ProcessingConfig(require_running=False)`). Os limiares ficam no topo de
`gait_check.py`.

## Métricas e metodologia

| Métrica | Vista | Como é calculada | Referência |
|---|---|---|---|
| Cadência (spm) | ambas | 60 / tempo médio entre passos (eventos de ambos os pés), validada pela frequência dominante (FFT) da oscilação da pelve | 170–180 |
| Flexão do joelho – contato | lateral | 180° − ângulo(quadril, joelho, tornozelo) no contato inicial | 15–25° |
| Flexão do joelho – apoio | lateral | pico entre contato e retirada do pé | 35–50° |
| Flexão do joelho – balanço | lateral | pico entre retirada do pé e próximo contato | 90–130° |
| Inclinação do tronco | lateral | ângulo (quadril→ombro) vs. vertical, + = à frente | 5–10° |
| Overstriding | lateral | distância horizontal tornozelo − pelve no contato (cm e % da perna) + ângulo da tíbia | < 10 cm |
| Oscilação vertical | lateral | amplitude da pelve em cada passo | 5–10 cm |
| Valgo dinâmico (FPPA) | posterior | desvio do joelho em relação à reta quadril–tornozelo no apoio médio (+ = medial) | < 8° |
| Queda pélvica | posterior | inclinação da linha dos quadris com o pé em apoio médio | < 5° |

**Eventos da passada**
- *Contato inicial (lateral)*: método de Zeni et al. (2008) — instante em que o
  calcanhar está mais à frente em relação à pelve. Funciona em esteira e em pista.
- *Retirada do pé (lateral)*: ponta do pé mais atrás em relação à pelve.
- *Apoio médio (posterior)*: centro do intervalo em que o tornozelo está abaixo
  do tornozelo contralateral.

**Conversão px → cm**: informando a altura do corredor, o comprimento da perna
em pixels (coxa + perna) é escalado pela proporção antropométrica de Winter
(0,491 × altura). Sem altura, as distâncias são dadas em % do comprimento da perna.

**Lado de referência (lateral)**: a perna mais próxima da câmera (maior
visibilidade média) é usada no resumo; a mais distante costuma ficar ocluída.

As faixas e textos ficam em `biomech/config.py` (`REFERENCES` e `INTERPRETATION`)
e podem ser ajustadas por nível do atleta ou velocidade.

## Protocolo de filmagem recomendado

- Câmera **fixa** (tripé), na altura do quadril, perpendicular ao plano de movimento
  (lateral) ou alinhada ao centro da esteira (posterior).
- ≥ 60 fps (120–240 fps é melhor para o contato inicial); boa iluminação.
- Corredor ocupando ≥ 50 % da altura do quadro, roupas justas e contrastantes.
- 10–20 s de corrida em ritmo estável (esteira facilita a análise).

## MediaPipe × YOLOv8-Pose

| | MediaPipe | YOLOv8-Pose |
|---|---|---|
| Pontos | 33 (inclui calcanhar e ponta do pé) | 17 COCO (sem pé) |
| Várias pessoas no quadro | segue 1 pessoa | detecta todas e segue o corredor |
| Velocidade em CPU | rápido | `n` rápido; `m`/`x` lentos sem GPU |
| GPU | não necessária | usa CUDA automaticamente se disponível |

Como o YOLOv8-Pose é integrado (`YoloPoseEstimator`):
- os 17 keypoints COCO são mapeados para os índices do MediaPipe; os pontos que
  não existem ficam `NaN` e a confiança de cada keypoint vira a "visibilidade";
- **seleção do corredor**: no 1º frame, a pessoa com maior área × confiança; nos
  seguintes, a mais próxima da posição anterior (ou de novo a maior, se o
  corredor for perdido) — útil em pista/rua com outras pessoas passando;
- **sem calcanhar/ponta do pé**: o contato inicial e a retirada do pé usam o
  tornozelo (erro típico de mais 1–2 frames) e a direção da corrida vem da
  orientação da cabeça (nariz − orelhas). O relatório avisa quando isso ocorre.

Outro estimador (ex.: RTMPose, OpenPose) pode ser plugado criando uma subclasse
de `PoseEstimator` e passando-a para `VideoAnalyzer(view, cfg, estimator=...)`.

## Limitações

- Análise 2D: rotações fora do plano da câmera e perspectiva distorcem ângulos.
- A detecção do contato por coordenadas tem erro típico de 1–2 frames.
- A pelve é usada como aproximação do centro de massa.
- Ferramenta de triagem: os achados devem ser confirmados por um profissional.
