"""
Полный пайплайн бенчмарка Foundation Models для авто-разметки дронов и птиц.

Запуск:
    python pipeline.py                 # всё подряд
    python pipeline.py --skip-labeling # только бенчмарк (если модели уже запускались)
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def banner(text: str) -> None:
    w = 64
    print(flush=True)
    print("╔" + "═" * w + "╗", flush=True)
    print("║" + text.center(w) + "║", flush=True)
    print("╚" + "═" * w + "╝", flush=True)


def step(n: int, total: int, text: str) -> None:
    print(f"\n[{n}/{total}] {text}", flush=True)
    print("─" * 50, flush=True)


def run(cmd: list) -> int:
    """Run command, show output live, return exit code."""
    proc = subprocess.run(cmd, stderr=subprocess.STDOUT)
    return proc.returncode


def check_prerequisites() -> bool:
    ok = True
    checks = [
        (Path("frames"),        "frames/         — кадры из видео"),
        (Path("ground_truth"),  "ground_truth/   — ручная разметка"),
        (Path("GroundingDINO/weights/groundingdino_swint_ogc.pth"),
                                "веса Grounding DINO"),
    ]
    for path, label in checks:
        status = "✓" if path.exists() else "✗"
        print(f"  {status}  {label}")
        if not path.exists():
            ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark pipeline")
    parser.add_argument("--frames", default="frames", help="Папка с кадрами")
    parser.add_argument("--skip-labeling", action="store_true",
                        help="Пропустить запуск моделей (если уже запускались)")
    parser.add_argument("--conf-yolo", type=float, default=0.05,
                        help="Порог уверенности для YOLO-World (default: 0.05)")
    parser.add_argument("--conf-dino", type=float, default=0.30,
                        help="Порог уверенности для Grounding DINO (default: 0.30)")
    parser.add_argument("--conf-ensemble", type=float, default=0.25,
                        help="Порог уверенности для Ensemble (default: 0.25)")
    args = parser.parse_args()

    banner("  DRONE / BIRD DETECTION BENCHMARK  ")
    print("""
  Сравнение Foundation Models для авто-разметки:
    • YOLO-World          (zero-shot, текстовые подсказки)
    • Grounding DINO      (transformer, языковая привязка)
    • YOLO-World + SAHI   (тайловый инференс 480×480, WBF)
    • Grounding DINO+SAHI (тайловый инференс 960×960, WBF)
    • Ensemble            (YOLO-World+SAHI ∪ GDINO+SAHI → WBF)
""")

    # ── 1. Prerequisites ──────────────────────────────────────────────────────
    step(1, 3 if args.skip_labeling else 3, "Проверка окружения")
    if not check_prerequisites():
        print("\n  Часть файлов отсутствует. Смотри README.md.")
        sys.exit(1)

    n_frames = len(list(Path(args.frames).glob("*.jpg")))
    n_gt = len(list(Path("ground_truth").glob("*.txt")))
    print(f"\n  Кадров: {n_frames}   Файлов разметки: {n_gt}", flush=True)

    py = sys.executable  # тот же Python, которым запустили pipeline.py

    # ── 2. Авто-разметка ──────────────────────────────────────────────────────
    if not args.skip_labeling:
        step(2, 3, "Авто-разметка (5 моделей)")

        models = [
            ("YOLO-World",           [py, "label.py", "--model", "yolo-world",
                                      "--conf", str(args.conf_yolo),
                                      "--frames", args.frames]),
            ("Grounding DINO",       [py, "label.py", "--model", "grounding-dino",
                                      "--conf", str(args.conf_dino),
                                      "--frames", args.frames]),
            ("YOLO-World + SAHI",    [py, "label.py", "--model", "yolo-world",
                                      "--sahi", "--conf", str(args.conf_yolo),
                                      "--frames", args.frames]),
            ("Grounding DINO + SAHI",[py, "label.py", "--model", "grounding-dino",
                                      "--sahi", "--conf", str(args.conf_dino),
                                      "--frames", args.frames]),
            ("Ensemble (WBF)",       [py, "label.py", "--model", "ensemble",
                                      "--conf", str(args.conf_ensemble),
                                      "--frames", args.frames]),
        ]

        t_total = time.perf_counter()
        for i, (name, cmd) in enumerate(models, 1):
            print(f"\n  [{i}/5] {name}")
            print("  " + "·" * 46)
            t0 = time.perf_counter()
            code = run(cmd)
            elapsed = time.perf_counter() - t0
            status = "✓" if code == 0 else f"✗ (код {code})"
            print(f"  {status}  ({elapsed:.1f}s)")

        print(f"\n  Авто-разметка завершена за {time.perf_counter() - t_total:.0f}s")

    # ── 3. Бенчмарк ───────────────────────────────────────────────────────────
    step(3, 3, "Подсчёт метрик")
    run([py, "benchmark.py"])

    banner("  ГОТОВО  ")
    print()


if __name__ == "__main__":
    main()
