"""
Benchmark: compare model predictions against ground truth.
Outputs precision/recall/mAP@0.5 table per model and per class.
"""

import time
from pathlib import Path

import numpy as np
import supervision as sv

CLASSES = {1: "bird", 2: "drone"}
GT_DIR = Path("ground_truth")
PRED_DIR = Path("predictions")
IOU_THRESHOLD = 0.5


def load_yolo_txt(txt_path: Path, img_w: int, img_h: int, with_conf: bool = False) -> sv.Detections:
    """Load YOLO-format .txt → supervision Detections (absolute xyxy coords)."""
    boxes, class_ids, confs = [], [], []

    if txt_path.exists():
        for line in txt_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            conf = float(parts[5]) if len(parts) >= 6 else 1.0
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append([x1, y1, x2, y2])
            class_ids.append(cid)
            confs.append(conf)

    if not boxes:
        return sv.Detections.empty()

    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        class_id=np.array(class_ids, dtype=int),
        confidence=np.array(confs, dtype=np.float32),
    )


def find_frames() -> list[Path]:
    """Return sorted list of frame stems that have a ground truth file."""
    stems = sorted(p.stem for p in GT_DIR.glob("*.txt"))
    return stems


def find_models() -> list[str]:
    return [p.name for p in PRED_DIR.iterdir() if p.is_dir()]


def box_area_pct(box: list, img_w: int, img_h: int) -> float:
    """Bounding box area as % of image."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    return 100.0 * w * h / (img_w * img_h)


def size_bucket(area_pct: float) -> str:
    if area_pct < 0.3:
        return "tiny (<0.3%)"
    elif area_pct < 1.0:
        return "small (0.3-1%)"
    else:
        return "large (>1%)"


def compute_metrics(
    gt_list: list[sv.Detections],
    pred_list: list[sv.Detections],
    sizes: list[tuple] | None = None,
) -> dict:
    """Compute TP/FP/FN and mAP@0.5 across all frames."""
    tp = fp = fn = 0
    detected_areas: list[float] = []
    missed_areas: list[float] = []

    for idx, (gt, pred) in enumerate(zip(gt_list, pred_list)):
        gt_used = set()
        pred_matched = set()
        img_w, img_h = sizes[idx] if sizes else (1920, 1080)

        if len(pred) > 0 and len(gt) > 0:
            iou_matrix = sv.box_iou_batch(pred.xyxy, gt.xyxy)
            for pi in range(len(pred)):
                best_iou = -1
                best_gi = -1
                for gi in range(len(gt)):
                    if gi in gt_used:
                        continue
                    iou = iou_matrix[pi, gi]
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                if (
                    best_iou >= IOU_THRESHOLD
                    and best_gi >= 0
                    and pred.class_id[pi] == gt.class_id[best_gi]
                ):
                    tp += 1
                    gt_used.add(best_gi)
                    pred_matched.add(pi)
                    detected_areas.append(box_area_pct(gt.xyxy[best_gi], img_w, img_h))
                else:
                    fp += 1
        else:
            fp += len(pred)

        for gi in range(len(gt)):
            area = box_area_pct(gt.xyxy[gi], img_w, img_h)
            if gi not in gt_used:
                missed_areas.append(area)
            elif len(pred) == 0:
                missed_areas.append(area)

        fn += len(gt) - len([g for g in range(len(gt)) if g in gt_used if len(gt) > 0])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # mAP@0.5 via supervision
    try:
        map_result = sv.MeanAveragePrecision.from_detections(
            predictions=pred_list,
            targets=gt_list,
        )
        map50 = map_result.map50
    except Exception:
        map50 = 0.0

    return {
        "precision": precision, "recall": recall, "map50": map50,
        "tp": tp, "fp": fp, "fn": fn,
        "detected_areas": detected_areas, "missed_areas": missed_areas,
    }


def compute_per_class(
    gt_list: list[sv.Detections],
    pred_list: list[sv.Detections],
    class_id: int,
    sizes: list[tuple] | None = None,
) -> dict:
    """Same metrics but filtered to a single class."""
    gt_filtered = []
    pred_filtered = []

    for gt, pred in zip(gt_list, pred_list):
        gt_mask = gt.class_id == class_id if len(gt) > 0 else np.array([], dtype=bool)
        pred_mask = pred.class_id == class_id if len(pred) > 0 else np.array([], dtype=bool)

        gt_f = sv.Detections(
            xyxy=gt.xyxy[gt_mask] if len(gt) > 0 else np.empty((0, 4)),
            class_id=gt.class_id[gt_mask] if len(gt) > 0 else np.array([], dtype=int),
        )
        pred_f = sv.Detections(
            xyxy=pred.xyxy[pred_mask] if len(pred) > 0 else np.empty((0, 4)),
            class_id=pred.class_id[pred_mask] if len(pred) > 0 else np.array([], dtype=int),
        )
        gt_filtered.append(gt_f)
        pred_filtered.append(pred_f)

    return compute_metrics(gt_filtered, pred_filtered, sizes)


MODEL_DISPLAY = {
    "yolo_world": "YOLO-World",
    "yolo_world_sahi": "YOLO-World+SAHI",
    "grounding_dino": "Grounding DINO",
    "grounding_dino_sahi": "Grounding DINO+SAHI",
    "ensemble": "Ensemble (WBF)",
}


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def print_table(results: dict[str, dict], gt_counts: dict) -> None:
    total_gt = sum(gt_counts.values())
    n_frames = sum(1 for _ in GT_DIR.glob("*.txt"))

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║              РЕЗУЛЬТАТЫ БЕНЧМАРКА                           ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"  Кадров: {n_frames}   Объектов всего: {total_gt}"
          f"  (bird: {gt_counts.get(1,0)}, drone: {gt_counts.get(2,0)})")
    print()

    # — общая таблица —
    W = 16
    print(f"  {'Модель':<{W}} {'Precision':>10} {'Recall':>8} {'F1':>6} {'mAP@0.5':>9}  {'TP':>4} {'FP':>4} {'FN':>4}")
    print("  " + "─" * 68)

    best_map = max(r["overall"]["map50"] for r in results.values())
    for name, r in results.items():
        o = r["overall"]
        display = MODEL_DISPLAY.get(name, name)
        marker = " ◀ лучший" if o["map50"] == best_map else ""
        print(
            f"  {display:<{W}}"
            f" {o['precision']:>10.2f}"
            f" {o['recall']:>8.2f}"
            f" {f1(o['precision'], o['recall']):>6.2f}"
            f" {o['map50']:>9.2f}"
            f"  {o['tp']:>4} {o['fp']:>4} {o['fn']:>4}"
            f"{marker}"
        )

    # — по классам —
    print()
    print(f"  {'По классам':}")
    print(f"  {'Модель':<{W}} {'':>6}{'bird':^22}{'drone':^22}")
    print(f"  {'':.<{W}} {'':>6}{'P':>6} {'R':>6} {'F1':>6}{'':>4}{'P':>6} {'R':>6} {'F1':>6}")
    print("  " + "─" * 68)

    for name, r in results.items():
        display = MODEL_DISPLAY.get(name, name)
        row = f"  {display:<{W}} {'':>6}"
        for cid in [1, 2]:
            m = r["per_class"].get(cid, {})
            p, rec = m.get("precision", 0), m.get("recall", 0)
            row += f"{p:>6.2f} {rec:>6.2f} {f1(p, rec):>6.2f}{'':>4}"
        print(row)

    # — по размерам —
    print()
    print("  По размеру объектов (% площади кадра):")
    print(f"  {'Модель':<{W}}  {'Нашёл':^30}  {'Пропустил':^30}")
    print(f"  {'':.<{W}}  {'tiny':>8} {'small':>8} {'large':>8}  {'tiny':>8} {'small':>8} {'large':>8}")
    print("  " + "─" * 68)

    def bucket_counts(areas: list[float]) -> dict:
        counts = {"tiny (<0.3%)": 0, "small (0.3-1%)": 0, "large (>1%)": 0}
        for a in areas:
            counts[size_bucket(a)] += 1
        return counts

    for name, r in results.items():
        display = MODEL_DISPLAY.get(name, name)
        o = r["overall"]
        det = bucket_counts(o.get("detected_areas", []))
        mis = bucket_counts(o.get("missed_areas", []))
        print(
            f"  {display:<{W}}"
            f"  {det['tiny (<0.3%)']:>8} {det['small (0.3-1%)']:>8} {det['large (>1%)']:>8}"
            f"  {mis['tiny (<0.3%)']:>8} {mis['small (0.3-1%)']:>8} {mis['large (>1%)']:>8}"
        )

    print()


def main() -> None:
    if not GT_DIR.exists():
        raise SystemExit("ground_truth/ directory not found")
    if not PRED_DIR.exists():
        raise SystemExit("predictions/ directory not found")

    stems = find_frames()
    if not stems:
        raise SystemExit("No .txt files found in ground_truth/")

    # load ground truth once (assume 640x480 for normalized coords → absolute)
    # actual resolution doesn't matter for normalized IoU comparison
    IMG_W, IMG_H = 1920, 1080  # will be overridden per-image if possible

    import cv2
    from pathlib import Path as P

    def get_img_size(stem: str) -> tuple[int, int]:
        for ext in (".jpg", ".jpeg", ".png"):
            p = P("frames") / f"{stem}{ext}"
            if p.exists():
                img = cv2.imread(str(p))
                if img is not None:
                    return img.shape[1], img.shape[0]
        return IMG_W, IMG_H

    gt_list = []
    gt_counts: dict[int, int] = {}
    sizes = []
    for stem in stems:
        w, h = get_img_size(stem)
        sizes.append((w, h))
        det = load_yolo_txt(GT_DIR / f"{stem}.txt", w, h)
        gt_list.append(det)
        for cid in det.class_id:
            gt_counts[cid] = gt_counts.get(cid, 0) + 1

    models = find_models()
    if not models:
        raise SystemExit("No model directories found in predictions/")

    results = {}
    for model_name in sorted(models):
        model_dir = PRED_DIR / model_name
        t0 = time.perf_counter()

        pred_list = []
        for stem, (w, h) in zip(stems, sizes):
            det = load_yolo_txt(model_dir / f"{stem}.txt", w, h)
            pred_list.append(det)

        overall = compute_metrics(gt_list, pred_list, sizes)
        per_class = {cid: compute_per_class(gt_list, pred_list, cid, sizes) for cid in CLASSES}

        results[model_name] = {
            "overall": overall,
            "per_class": per_class,
            "time": time.perf_counter() - t0,
        }

    print_table(results, gt_counts)


if __name__ == "__main__":
    main()
