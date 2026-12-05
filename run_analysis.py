#!/usr/bin/env python3
"""CLI: analisa um vídeo de corrida e grava vídeo anotado, gráficos e relatório.

Exemplo:
    python run_analysis.py corrida_lateral.mp4 --view lateral --height 178
    python run_analysis.py corrida_lateral.mp4 --backend yolo --model full
"""
import argparse
import logging
from pathlib import Path

from biomech import ProcessingConfig, VideoAnalyzer
from biomech.report import build_markdown
from biomech.visualization import save_figures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--view", choices=["lateral", "posterior"], default="lateral")
    p.add_argument("--height", type=float, default=None, help="altura do corredor (cm)")
    p.add_argument("--backend", choices=["mediapipe", "yolo"], default="mediapipe",
                   help="estimador de pose: MediaPipe (33 pontos) ou YOLOv8-Pose (17 pontos COCO)")
    p.add_argument("--model", default="full",
                   help="lite | full | heavy (YOLO: n | m | x) ou arquivo de pesos YOLO, "
                        "ex.: yolov8s-pose.pt")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--force", action="store_true",
                   help="calcula as métricas mesmo se nenhuma corrida for detectada")
    p.add_argument("--no-video", action="store_true", help="não renderiza o vídeo anotado")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = ProcessingConfig(pose_backend=args.backend, model_variant=args.model,
                           runner_height_cm=args.height, require_running=not args.force)

    def progress(frac, msg):
        print(f"\r[{frac:6.1%}] {msg:<60}", end="", flush=True)

    out = VideoAnalyzer(args.view, cfg).run(args.video, args.out, render=not args.no_video,
                                            progress=progress)
    print()
    figs = save_figures(out.result, args.out, args.video.stem)
    report = build_markdown(out.result)
    report_path = args.out / f"{args.video.stem}_relatorio.md"
    report_path.write_text(report, encoding="utf-8")

    print(report)
    gait = out.result.gait
    if not out.result.metrics_valid:
        print(f"\n⛔ {gait.message}. Métricas não calculadas.")
    print("\nArquivos gerados:")
    for f in [out.video_path, out.csv_path, out.json_path, report_path, *figs]:
        if f:
            print("  -", f)
    if not out.result.metrics_valid:
        raise SystemExit(2)  # código de saída != 0 para uso em scripts/lote


if __name__ == "__main__":
    main()
