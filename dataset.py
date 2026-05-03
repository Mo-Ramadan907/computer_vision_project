import csv
from pathlib import Path
from collections import defaultdict

import cv2
import yaml


CROPPED_DATASET_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/cropped_dataset"
UNCROPPED_DATASET_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split"
DATASET_YAML = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset.yaml"


def load_yaml_config(yaml_path):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    names = cfg["names"]
    if isinstance(names, list):
        classes = {name: i for i, name in enumerate(names)}
    else:
        classes = {v: k for k, v in names.items()}

    id_to_name = {v: k for k, v in classes.items()}
    return classes, id_to_name, cfg


def yolo_box_to_pixel(cx, cy, w, h, img_w, img_h):
    x_min = int((cx - w / 2) * img_w)
    y_min = int((cy - h / 2) * img_h)
    x_max = int((cx + w / 2) * img_w)
    y_max = int((cy + h / 2) * img_h)
    return x_min, y_min, x_max, y_max


def crop_signs_from_yolo(
    dataset_dir=UNCROPPED_DATASET_DIR,
    yaml_path=DATASET_YAML,
    output_dir="data/cropped",
    splits=("train", "val", "test"),
    min_size=20
):
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    _, id_to_name, _ = load_yaml_config(yaml_path)
    counts = defaultdict(int)

    for split in splits:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split

        if not img_dir.exists():
            print(f"  Skipping '{split}' - not found: {img_dir}")
            continue

        img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        print(f"  {split}: {len(img_paths)} images")

        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            label_path = lbl_dir / img_path.with_suffix(".txt").name
            if not label_path.exists():
                continue

            lines = label_path.read_text().strip().splitlines()
            for idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                class_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])

                x1, y1, x2, y2 = yolo_box_to_pixel(cx, cy, w, h, img_w, img_h)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)

                if (x2 - x1) < min_size or (y2 - y1) < min_size:
                    continue

                crop = img[y1:y2, x1:x2]
                class_name = id_to_name.get(class_id, f"class_{class_id}")
                save_dir = output_dir / class_name
                save_dir.mkdir(parents=True, exist_ok=True)

                fname = f"{split}_{img_path.stem}_{idx:03d}.jpg"
                cv2.imwrite(str(save_dir / fname), crop)
                counts[class_name] += 1

    total = sum(counts.values())
    print(f"\nTotal crops saved: {total}")
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n}")
    return counts


def _detect_path_column(df):
    for col in ["image_path", "path", "filename", "img_path", "Image", "image"]:
        if col in df.columns:
            return col
    return df.columns[0]


def _detect_class_column(df):
    for col in ["class", "label", "class_id", "category", "ClassId", "type"]:
        if col in df.columns:
            return col
    for col in df.columns:
        if col.lower() in ("class", "label"):
            return col
    return df.columns[-1]


def _detect_roi_columns(df):
    coords = ["x1", "x", "xmin", "x_min", "roi_x"]
    for col in coords:
        if col in df.columns:
            return True
    if "roi" in df.columns or "ROI" in df.columns or "bbox" in df.columns:
        return True
    return False


def _parse_roi(row, df):
    roi_col = None
    for col in ["roi", "ROI", "bbox", "box"]:
        if col in df.columns:
            roi_col = row[col]
            break

    if roi_col is not None and isinstance(roi_col, str) and "," in roi_col:
        try:
            coords = [int(float(x.strip())) for x in roi_col.split(",")]
            if len(coords) == 4:
                return coords
        except ValueError:
            pass

    coord_cols = [
        ["x1", "y1", "x2", "y2"],
        ["x_min", "y_min", "x_max", "y_max"],
        ["xmin", "ymin", "xmax", "ymax"],
        ["x", "y", "w", "h"],
        ["left", "top", "right", "bottom"],
    ]
    for cols in coord_cols:
        if all(c in df.columns for c in cols):
            try:
                return [int(float(row[c])) for c in cols]
            except ValueError:
                continue

    return None


def load_cropped_csv(
    csv_path,
    images_base_dir=None,
    filter_method="gaussian",
    target_size=(64, 64),
):
    import pandas as pd
    from preprocessing import prepare_crop

    csv_path = Path(csv_path)
    if images_base_dir is None:
        images_base_dir = csv_path.parent
    else:
        images_base_dir = Path(images_base_dir)

    df = pd.read_csv(csv_path)

    path_col = _detect_path_column(df)
    class_col = _detect_class_column(df)
    has_roi = _detect_roi_columns(df)

    images, labels = [], []
    missing = 0

    for _, row in df.iterrows():
        raw_path = row[path_col]
        img_path = Path(raw_path)

        if not img_path.is_absolute():
            resolved = images_base_dir / img_path
            if not resolved.exists():
                resolved = images_base_dir / img_path.name
            img_path = resolved

        if not img_path.exists():
            missing += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            missing += 1
            continue

        if has_roi:
            roi = _parse_roi(row, df)
            if roi and len(roi) == 4:
                x1, y1, x2, y2 = roi
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                h, w = img.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 > x1 and y2 > y1:
                    img = img[y1:y2, x1:x2]

        processed = prepare_crop(img, filter_method=filter_method, target_size=target_size)
        images.append(processed)
        labels.append(str(row[class_col]))

    print(f"Loaded {len(images)} samples from {csv_path} (missing: {missing})")
    return images, labels


if __name__ == "__main__":
    crop_signs_from_yolo()
