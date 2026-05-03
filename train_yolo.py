import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from preprocessing import preprocess


UNCROPPED_DATASET_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split"
DATASET_YAML = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset.yaml"
WEIGHTS_DIR = "weights"


def preprocess_dataset_images(dataset_dir, splits, filter_method="gaussian", kernel_size=5):
    dataset_dir = Path(dataset_dir)

    for split in splits:
        img_dir = dataset_dir / "images" / split
        if not img_dir.exists():
            continue

        backup_dir = dataset_dir / "images_backup" / split
        backup_dir.mkdir(parents=True, exist_ok=True)

        img_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        for img_path in img_paths:
            backup = backup_dir / img_path.name
            if not backup.exists():
                shutil.copy(img_path, backup)

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            filtered = preprocess(img, method=filter_method, kernel_size=kernel_size)
            cv2.imwrite(str(img_path), filtered)

    print(f"Preprocessing ({filter_method}) applied to {dataset_dir}")


def train_yolo(
    data_yaml=DATASET_YAML,
    dataset_dir=UNCROPPED_DATASET_DIR,
    model_size="n",
    epochs=50,
    imgsz=640,
    batch=16,
    lr0=0.01,
    patience=15,
    output_dir=WEIGHTS_DIR,
    pretrained=True,
    device="",
    filter_method=None,
    splits=("train", "val", "test"),
):
    if filter_method and dataset_dir:
        preprocess_dataset_images(dataset_dir, splits, filter_method=filter_method)

    model_name = f"yolov8{model_size}.pt" if pretrained else f"yolov8{model_size}.yaml"
    model = YOLO(model_name)

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        patience=patience,
        project=output_dir,
        name="yolo_traffic",
        exist_ok=True,
        device=device,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

    best_weights = Path(output_dir) / "yolo_traffic" / "weights" / "best.pt"
    dest = Path(output_dir) / "yolo_best.pt"
    if best_weights.exists():
        shutil.copy(best_weights, dest)
        print(f"Best weights saved to {dest}")

    return results


def evaluate_yolo(model_path, data_yaml=DATASET_YAML, imgsz=640, device=""):
    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=True)

    print("\n--- YOLOv8 Evaluation ---")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")

    return {
        "map50":      metrics.box.map50,
        "map50_95":   metrics.box.map,
        "precision":  metrics.box.mp,
        "recall":     metrics.box.mr,
    }


if __name__ == "__main__":
    train_yolo()
