#!/usr/bin/env python3
"""CLI: analisa um vídeo de corrida e grava vídeo anotado, gráficos e relatório.

Exemplo:
    python run_analysis.py corrida_lateral.mp4 --view lateral --height 178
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
    p.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--no-video", action="store_true", help="não renderiza o vídeo anotado")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = ProcessingConfig(model_variant=args.model, runner_height_cm=args.height)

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
    print("\nArquivos gerados:")
    for f in [out.video_path, out.csv_path, out.json_path, report_path, *figs]:
        if f:
            print("  -", f)


if __name__ == "__main__":
    main()
