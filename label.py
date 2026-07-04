"""
Auto-labeling script: runs YOLO-World or Grounding DINO on frames,
saves YOLO .txt predictions to predictions/<model_name>/.
"""

import argparse
import time
from pathlib import Path

from tqdm import tqdm

CLASS_MAP = {
    "bird": 1,
    "drone": 2,
    "uav": 2,
    "aircraft": 2,
}

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png"}


# ── utils ─────────────────────────────────────────────────────────────────────

def save_predictions(out_path: Path, detections: list) -> None:
    """Write YOLO format: class_id cx cy w h conf."""
    with open(out_path, "w") as f:
        for det in detections:
            class_id, cx, cy, w, h = det[0], det[1], det[2], det[3], det[4]
            conf = det[5] if len(det) > 5 else 1.0
            f.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.6f}\n")


def get_tiles(img_w: int, img_h: int, tile: int = 640, overlap: float = 0.2) -> list:
    """Generate tile coordinates (x1,y1,x2,y2) with overlap."""
    step = int(tile * (1 - overlap))
    tiles = []
    for y in range(0, img_h, step):
        for x in range(0, img_w, step):
            x2 = min(x + tile, img_w)
            y2 = min(y + tile, img_h)
            x1 = max(0, x2 - tile)
            y1 = max(0, y2 - tile)
            tiles.append((x1, y1, x2, y2))
    return tiles


def _wbf(per_source: list, img_w: int, img_h: int,
         iou_thr: float = 0.35, skip_thr: float = 0.01) -> list:
    """Weighted Box Fusion across tiles or models (no external deps).

    Each source is a list of [x1,y1,x2,y2,conf,class_id] in absolute pixel coords.
    Overlapping boxes are merged into a confidence-weighted average position.
    """
    def _iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / union if union > 0 else 0.0

    all_boxes = [b for src in per_source for b in src if b[4] >= skip_thr]
    if not all_boxes:
        return []

    # process each class independently
    by_class: dict = {}
    for box in all_boxes:
        by_class.setdefault(int(box[5]), []).append(box)

    result = []
    for cid, boxes in by_class.items():
        boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
        clusters: list[list] = []

        for box in boxes:
            best_ci, best_iou = -1, iou_thr
            for ci, cluster in enumerate(clusters):
                iou_val = _iou(box, cluster[0])  # compare to highest-conf rep
                if iou_val >= best_iou:
                    best_iou, best_ci = iou_val, ci
            if best_ci >= 0:
                clusters[best_ci].append(box)
            else:
                clusters.append([box])

        for cluster in clusters:
            total = sum(b[4] for b in cluster)
            wx1 = sum(b[0] * b[4] for b in cluster) / total
            wy1 = sum(b[1] * b[4] for b in cluster) / total
            wx2 = sum(b[2] * b[4] for b in cluster) / total
            wy2 = sum(b[3] * b[4] for b in cluster) / total
            score = total / len(cluster)
            result.append([wx1, wy1, wx2, wy2, score, cid])

    return result


def _to_detections(kept: list, img_w: int, img_h: int) -> tuple:
    """Convert absolute [x1,y1,x2,y2,conf,class_id] → normalized (class_id,cx,cy,w,h,conf).

    Returns (detections_list, counts_dict).
    """
    detections, counts = [], {}
    for x1, y1, x2, y2, score, class_id in kept:
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        detections.append((class_id, cx, cy, w, h, score))
        label = "bird" if class_id == 1 else "drone"
        counts[label] = counts.get(label, 0) + 1
    return detections, counts


def _log_frame(name: str, detections: list) -> None:
    counts = {}
    for det in detections:
        label = "bird" if det[0] == 1 else "drone"
        counts[label] = counts.get(label, 0) + 1
    summary = ", ".join(f"{v}x{k}" for k, v in counts.items()) if counts else "0 objects"
    tqdm.write(f"  {name} → {len(detections)} objects ({summary})")


# ── SAHI tile predictors ──────────────────────────────────────────────────────

def _yolo_sahi_boxes(model, img, img_w: int, img_h: int,
                     conf: float, tile_size: int = 480) -> list:
    """Run YOLO-World with tiling. Returns per-tile box lists for WBF."""
    tiles = get_tiles(img_w, img_h, tile_size, overlap=0.2)
    per_tile = []
    for tx1, ty1, tx2, ty2 in tiles:
        results = model.predict(img[ty1:ty2, tx1:tx2], conf=conf, verbose=False)
        tile_boxes = []
        for box in results[0].boxes:
            cls_name = model.names[int(box.cls[0])]
            class_id = CLASS_MAP.get(cls_name)
            if class_id is None:
                continue
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            tile_boxes.append([tx1 + bx1, ty1 + by1, tx1 + bx2, ty1 + by2,
                                float(box.conf[0]), class_id])
        per_tile.append(tile_boxes)
    return per_tile


def _gdino_sahi_boxes(model, transform, img_pil, img_w: int, img_h: int,
                      conf: float, tile_size: int = 960) -> list:
    """Run Grounding DINO with tiling. Returns per-tile box lists for WBF."""
    from groundingdino.util.inference import predict

    PROMPT = "bird . drone . uav . aircraft"
    BOX_THRESHOLD = max(conf, 0.30)
    TEXT_THRESHOLD = 0.25

    tiles = get_tiles(img_w, img_h, tile_size, overlap=0.2)
    per_tile = []
    for tx1, ty1, tx2, ty2 in tiles:
        tile_pil = img_pil.crop((tx1, ty1, tx2, ty2))
        tile_w, tile_h = tile_pil.size
        tile_tensor, _ = transform(tile_pil, None)

        boxes, logits, phrases = predict(
            model=model, image=tile_tensor, caption=PROMPT,
            box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
        )

        tile_boxes = []
        for box, logit, phrase in zip(boxes.tolist(), logits.tolist(), phrases):
            phrase_clean = phrase.strip().lower()
            class_id = CLASS_MAP.get(phrase_clean)
            if class_id is None:
                for key, cid in CLASS_MAP.items():
                    if key in phrase_clean:
                        class_id = cid
                        break
            if class_id is None:
                continue
            cx_t, cy_t, bw_t, bh_t = box
            x1 = tx1 + (cx_t - bw_t / 2) * tile_w
            y1 = ty1 + (cy_t - bh_t / 2) * tile_h
            x2 = tx1 + (cx_t + bw_t / 2) * tile_w
            y2 = ty1 + (cy_t + bh_t / 2) * tile_h
            tile_boxes.append([x1, y1, x2, y2, float(logit), class_id])
        per_tile.append(tile_boxes)
    return per_tile


# ── model loaders ─────────────────────────────────────────────────────────────

def _load_yolo():
    from ultralytics import YOLOWorld
    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(["bird", "drone", "uav", "aircraft"])
    return model


def _load_gdino():
    from groundingdino.util.inference import load_model
    import groundingdino.datasets.transforms as T

    model = load_model(
        "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
        "GroundingDINO/weights/groundingdino_swint_ogc.pth",
    )
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, transform


# ── runners ───────────────────────────────────────────────────────────────────

def run_yolo_world(frames_dir: Path, out_dir: Path, conf: float) -> None:
    model = _load_yolo()
    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    total = 0

    for img_path in tqdm(frames, desc="YOLO-World"):
        try:
            results = model.predict(str(img_path), conf=conf, verbose=False)
            detections = []
            for box in results[0].boxes:
                cls_name = model.names[int(box.cls[0])]
                class_id = CLASS_MAP.get(cls_name)
                if class_id is None:
                    continue
                cx, cy, w, h = box.xywhn[0].tolist()
                detections.append((class_id, cx, cy, w, h, float(box.conf[0])))
            save_predictions(out_dir / f"{img_path.stem}.txt", detections)
            total += len(detections)
            _log_frame(img_path.name, detections)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")
            save_predictions(out_dir / f"{img_path.stem}.txt", [])

    print(f"\nTotal: {len(frames)} frames, found: {total} objects")


def run_grounding_dino(frames_dir: Path, out_dir: Path, conf: float) -> None:
    from groundingdino.util.inference import load_image, predict

    gdino, _ = _load_gdino()
    PROMPT = "bird . drone . uav . aircraft"
    BOX_THRESHOLD = max(conf, 0.30)
    TEXT_THRESHOLD = 0.25

    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    total = 0

    for img_path in tqdm(frames, desc="Grounding DINO"):
        try:
            image_source, image = load_image(str(img_path))
            boxes, logits, phrases = predict(
                model=gdino, image=image, caption=PROMPT,
                box_threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            )
            detections = []
            for box, logit, phrase in zip(boxes.tolist(), logits.tolist(), phrases):
                phrase_clean = phrase.strip().lower()
                class_id = CLASS_MAP.get(phrase_clean)
                if class_id is None:
                    for key, cid in CLASS_MAP.items():
                        if key in phrase_clean:
                            class_id = cid
                            break
                if class_id is None:
                    continue
                cx, cy, w, h = box
                detections.append((class_id, cx, cy, w, h, float(logit)))
            save_predictions(out_dir / f"{img_path.stem}.txt", detections)
            total += len(detections)
            _log_frame(img_path.name, detections)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")
            save_predictions(out_dir / f"{img_path.stem}.txt", [])

    print(f"\nTotal: {len(frames)} frames, found: {total} objects")


def run_yolo_world_sahi(frames_dir: Path, out_dir: Path, conf: float) -> None:
    import cv2

    model = _load_yolo()
    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    total = 0

    for img_path in tqdm(frames, desc="YOLO-World+SAHI"):
        try:
            img = cv2.imread(str(img_path))
            img_h, img_w = img.shape[:2]
            per_tile = _yolo_sahi_boxes(model, img, img_w, img_h, conf, tile_size=480)
            kept = _wbf(per_tile, img_w, img_h)
            detections, _ = _to_detections(kept, img_w, img_h)
            save_predictions(out_dir / f"{img_path.stem}.txt", detections)
            total += len(detections)
            _log_frame(img_path.name, detections)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")
            save_predictions(out_dir / f"{img_path.stem}.txt", [])

    print(f"\nTotal: {len(frames)} frames, found: {total} objects")


def run_grounding_dino_sahi(frames_dir: Path, out_dir: Path, conf: float) -> None:
    from PIL import Image

    gdino, transform = _load_gdino()
    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    total = 0

    for img_path in tqdm(frames, desc="Grounding DINO+SAHI"):
        try:
            img_pil = Image.open(img_path).convert("RGB")
            img_w, img_h = img_pil.size
            per_tile = _gdino_sahi_boxes(gdino, transform, img_pil, img_w, img_h, conf, tile_size=960)
            kept = _wbf(per_tile, img_w, img_h)
            detections, _ = _to_detections(kept, img_w, img_h)
            save_predictions(out_dir / f"{img_path.stem}.txt", detections)
            total += len(detections)
            _log_frame(img_path.name, detections)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")
            save_predictions(out_dir / f"{img_path.stem}.txt", [])

    print(f"\nTotal: {len(frames)} frames, found: {total} objects")


def run_ensemble(frames_dir: Path, out_dir: Path, conf: float) -> None:
    """YOLO-World+SAHI + Grounding DINO+SAHI merged with WBF."""
    import cv2
    from PIL import Image

    print("Loading YOLO-World...")
    yolo = _load_yolo()
    print("Loading Grounding DINO...")
    gdino, transform = _load_gdino()

    frames = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    total = 0

    for img_path in tqdm(frames, desc="Ensemble"):
        try:
            img_cv = cv2.imread(str(img_path))
            img_h, img_w = img_cv.shape[:2]
            img_pil = Image.open(img_path).convert("RGB")

            # each model does tiled inference → WBF within itself
            yolo_tiles = _yolo_sahi_boxes(yolo, img_cv, img_w, img_h, conf, tile_size=480)
            gdino_tiles = _gdino_sahi_boxes(gdino, transform, img_pil, img_w, img_h, conf, tile_size=960)
            yolo_merged = _wbf(yolo_tiles, img_w, img_h)
            gdino_merged = _wbf(gdino_tiles, img_w, img_h)

            # ensemble: WBF across both models (higher iou_thr = more merging)
            kept = _wbf([yolo_merged, gdino_merged], img_w, img_h, iou_thr=0.4)
            detections, _ = _to_detections(kept, img_w, img_h)
            save_predictions(out_dir / f"{img_path.stem}.txt", detections)
            total += len(detections)
            _log_frame(img_path.name, detections)
        except Exception as e:
            tqdm.write(f"  ERROR {img_path.name}: {e}")
            save_predictions(out_dir / f"{img_path.stem}.txt", [])

    print(f"\nTotal: {len(frames)} frames, found: {total} objects")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label frames with foundation models")
    parser.add_argument("--frames", type=Path, default=Path("frames"))
    parser.add_argument(
        "--model",
        choices=["yolo-world", "grounding-dino", "ensemble"],
        default="yolo-world",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--sahi", action="store_true", help="Use SAHI tiled inference")
    args = parser.parse_args()

    if not args.frames.exists():
        raise SystemExit(f"Frames directory not found: {args.frames}")

    if args.model == "ensemble":
        model_key = "ensemble"
        args.sahi = True
    else:
        model_key = args.model.replace("-", "_")
        if args.sahi:
            model_key += "_sahi"

    out_dir = Path("predictions") / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    sahi_tag = " +SAHI" if args.sahi else ""
    print(f"Model: {args.model}{sahi_tag} | conf={args.conf} | output: {out_dir}")
    t0 = time.perf_counter()

    if args.model == "yolo-world":
        (run_yolo_world_sahi if args.sahi else run_yolo_world)(args.frames, out_dir, args.conf)
    elif args.model == "grounding-dino":
        (run_grounding_dino_sahi if args.sahi else run_grounding_dino)(args.frames, out_dir, args.conf)
    else:
        run_ensemble(args.frames, out_dir, args.conf)

    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
