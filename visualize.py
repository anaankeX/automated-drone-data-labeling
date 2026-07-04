"""
Visualize ground truth (green dashed) and model predictions (colored) on frames.
"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm

CLASS_NAMES = {1: "bird", 2: "drone"}
COLOR_GT = (0, 255, 0)
COLOR_PRED = {
    1: (0, 215, 255),  # yellow — bird
    2: (0, 0, 255),    # red — drone
}
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


def load_yolo_txt(txt_path: Path, img_w: int, img_h: int) -> list[tuple]:
    """Returns list of (class_id, x1, y1, x2, y2, conf_or_None)."""
    if not txt_path.exists():
        return []
    result = []
    for line in txt_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        conf = float(parts[5]) if len(parts) > 5 else None
        x1 = int((cx - w / 2) * img_w)
        y1 = int((cy - h / 2) * img_h)
        x2 = int((cx + w / 2) * img_w)
        y2 = int((cy + h / 2) * img_h)
        result.append((cid, x1, y1, x2, y2, conf))
    return result


def draw_dashed_rect(img, x1: int, y1: int, x2: int, y2: int, color, dash_len=10, thickness=2):
    """Draw a dashed rectangle."""
    pts = [(x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)]
    for sx, sy, ex, ey in pts:
        total = max(abs(ex - sx), abs(ey - sy))
        steps = max(total // (dash_len * 2), 1)
        for i in range(steps):
            t0 = i * 2 * dash_len / total
            t1 = min((i * 2 + 1) * dash_len / total, 1.0)
            p0 = (int(sx + (ex - sx) * t0), int(sy + (ey - sy) * t0))
            p1 = (int(sx + (ex - sx) * t1), int(sy + (ey - sy) * t1))
            cv2.line(img, p0, p1, color, thickness)


def draw_label(img, text: str, x1: int, y1: int, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.5, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    bg_y1 = max(y1 - th - 6, 0)
    cv2.rectangle(img, (x1, bg_y1), (x1 + tw + 4, y1), color, -1)
    cv2.putText(img, text, (x1 + 2, y1 - 3), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)


def visualize_frame(
    img_path: Path,
    gt_path: Path,
    pred_path: Path,
    out_path: Path,
) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")
    h, w = img.shape[:2]

    for cid, x1, y1, x2, y2, _ in load_yolo_txt(gt_path, w, h):
        draw_dashed_rect(img, x1, y1, x2, y2, COLOR_GT, thickness=2)
        draw_label(img, CLASS_NAMES.get(cid, str(cid)), x1, y1, COLOR_GT)

    for cid, x1, y1, x2, y2, conf in load_yolo_txt(pred_path, w, h):
        color = COLOR_PRED.get(cid, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = CLASS_NAMES.get(cid, str(cid))
        if conf is not None:
            label += f" {conf:.2f}"
        draw_label(img, label, x1, y2, color)

    cv2.imwrite(str(out_path), img)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize ground truth and predictions")
    parser.add_argument("--frames", type=Path, default=Path("frames"))
    parser.add_argument(
        "--model",
        choices=["yolo-world", "grounding-dino", "yolo-world-sahi",
                 "grounding-dino-sahi", "ensemble"],
        default="yolo-world",
    )
    parser.add_argument("--gt", type=Path, default=Path("ground_truth"))
    parser.add_argument("--output", type=Path, default=Path("visualized"))
    args = parser.parse_args()

    model_key = args.model.replace("-", "_")
    pred_dir = Path("predictions") / model_key
    args.output.mkdir(parents=True, exist_ok=True)

    frames = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not frames:
        raise SystemExit(f"No images found in {args.frames}")

    print(f"Model: {args.model} | predictions: {pred_dir} | output: {args.output}")

    for img_path in tqdm(frames, desc="Visualizing"):
        try:
            gt_path = args.gt / f"{img_path.stem}.txt"
            pred_path = pred_dir / f"{img_path.stem}.txt"
            out_path = args.output / img_path.name
            visualize_frame(img_path, gt_path, pred_path, out_path)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")

    print(f"Saved to {args.output}/")


if __name__ == "__main__":
    main()
