# 🏃 biomecanic_run — Análise Biomecânica da Corrida por Vídeo

Sistema em Python que estima a pose do corredor (MediaPipe PoseLandmarker),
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
├── biomech/
│   ├── config.py             # Índices dos landmarks, parâmetros, FAIXAS DE REFERÊNCIA
│   ├── pose_estimator.py     # Interface PoseEstimator + MediaPipe (troca p/ YOLOv8 aqui)
│   ├── geometry.py           # Ângulos 2D vetorizados (joelho, tronco, tíbia, FPPA)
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

Saídas em `outputs/`: `*_analise.mp4`, `*_series.png`, `*_ciclos.png`,
`*_relatorio.md`, `*_metrics.json`, `*_timeseries.csv`, `*_landmarks.npz`.

Testes:

```bash
python -m pytest -q
```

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

## Usar YOLOv8-Pose em vez do MediaPipe

Implemente uma classe derivada de `biomech.pose_estimator.PoseEstimator` cujo
`process()` retorne um array `(33, 4)` com os 17 keypoints COCO mapeados para os
índices do MediaPipe (ombros 11/12, quadris 23/24, joelhos 25/26, tornozelos
27/28) e `NaN` nos demais, e passe-a para `VideoAnalyzer(view, cfg, estimator=...)`.
Sem calcanhar e ponta do pé, use o tornozelo no lugar do calcanhar para os eventos.

## Limitações

- Análise 2D: rotações fora do plano da câmera e perspectiva distorcem ângulos.
- A detecção do contato por coordenadas tem erro típico de 1–2 frames.
- A pelve é usada como aproximação do centro de massa.
- Ferramenta de triagem: os achados devem ser confirmados por um profissional.
