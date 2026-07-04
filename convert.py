import json
from pathlib import Path

CLASS_MAP = {"bird": 1, "drone": 2}

gt_dir = Path("ground_truth")

for json_path in sorted(gt_dir.glob("*.json")):
    with open(json_path) as f:
        data = json.load(f)

    img_w = data["imageWidth"]
    img_h = data["imageHeight"]
    lines = []

    for shape in data["shapes"]:
        label = shape["label"].lower()
        class_id = CLASS_MAP.get(label)
        if class_id is None:
            print(f"  Неизвестный класс: {label}, пропускаю")
            continue

        (x1, y1), (x2, y2) = shape["points"]
        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        w = abs(x2 - x1) / img_w
        h = abs(y2 - y1) / img_h

        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    txt_path = gt_dir / json_path.with_suffix(".txt").name
    txt_path.write_text("\n".join(lines))
    print(f"✓ {json_path.name} → {txt_path.name} ({len(lines)} объектов)")

print("Готово.")
