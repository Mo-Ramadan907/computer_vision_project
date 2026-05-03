import json
from pathlib import Path

import cv2
import joblib
import numpy as np

from dataset import load_yaml_config, yolo_box_to_pixel
from inference import load_detector
from evaluation import (
    compute_map,
    evaluate_classifier,
    compare_classifiers,
)
from visualization import (
    plot_feature_importance,
    create_detection_grid,
)


WEIGHTS_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/traffic_sign_recognition/weights"
UNCROPPED_DATASET_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split"
DATASET_YAML = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset.yaml"
RESULTS_DIR = "results"


def load_test_ground_truth(dataset_dir, yaml_path, split="test"):
    dataset_dir = Path(dataset_dir)
    _, id_to_name, _ = load_yaml_config(yaml_path)

    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split

    if not img_dir.exists():
        raise FileNotFoundError(f"Split folder not found: {img_dir}")

    img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    gt_boxes, gt_classes = [], []
    valid_paths = []

    for img_path in img_paths:
        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        img_h, img_w = img.shape[:2]

        lines = lbl_path.read_text().strip().splitlines()
        boxes, classes = [], []

        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            class_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            x1, y1, x2, y2 = yolo_box_to_pixel(cx, cy, w, h, img_w, img_h)

            boxes.append((x1, y1, x2, y2))
            classes.append(class_id)

        if boxes:
            gt_boxes.append(boxes)
            gt_classes.append(classes)
            valid_paths.append(img_path)

    return valid_paths, gt_boxes, gt_classes


def run_full_evaluation(
    weights_dir=WEIGHTS_DIR,
    dataset_dir=UNCROPPED_DATASET_DIR,
    yaml_path=DATASET_YAML,
    results_dir=RESULTS_DIR,
    filter_method=None,
    splits=['val'],
    max_images=None,
):
    # default splits
    if splits is None:
        splits = ["test"]

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading detector...")
    detector = load_detector(weights_dir=weights_dir, filter_method=filter_method)

    print("Loading XGBoost model...")
    xgb_model = joblib.load(Path(weights_dir) / "xgb_model.pkl")
    label_encoder = joblib.load(Path(weights_dir) / "xgb_label_encoder.pkl")
    class_names = list(label_encoder.classes_)

    all_map_results = {}

    for split in splits:
        print(f"\n=== Evaluating split: {split} ===")

        test_images, gt_boxes, gt_classes = load_test_ground_truth(
            dataset_dir, yaml_path, split=split
        )

        if max_images:
            test_images = test_images[:max_images]
            gt_boxes = gt_boxes[:max_images]
            gt_classes = gt_classes[:max_images]

        print(f"Evaluating on {len(test_images)} images...")

        all_eval_data, yolo_cls_preds, xgb_cls_preds, cls_gt = \
            detector.evaluate_on_annotations(test_images, gt_boxes, gt_classes)

        map_results = compute_map(all_eval_data, iou_threshold=0.5)
        all_map_results[split] = map_results

        print(f"mAP@0.5 ({split}): {map_results['mAP']:.4f}")

        for cls_id, ap in map_results["per_class_ap"].items():
            name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
            print(f"  {name}: AP={ap:.4f}")

        # save per split
        with open(results_dir / f"map_results_{split}.json", "w") as f:
            json.dump(
                {str(k): v for k, v in map_results["per_class_ap"].items()},
                f,
                indent=2,
            )

        # classification evaluation
        if cls_gt:
            gt_int = [int(x) for x in cls_gt]

            xgb_int = [
                label_encoder.transform([x])[0] if isinstance(x, str) else int(x)
                for x in xgb_cls_preds
            ]

            yolo_int = [int(x) for x in yolo_cls_preds]

            print("\n--- XGBoost ---")
            evaluate_classifier(
                gt_int, xgb_int,
                class_names=class_names,
                save_dir=results_dir / f"xgb_{split}"
            )

            compare_classifiers(
                yolo_int, xgb_int, gt_int,
                class_names=class_names,
                save_dir=results_dir / f"compare_{split}"
            )

    # Feature importance
    plot_feature_importance(
        xgb_model,
        top_n=30,
        save_path=results_dir / "feature_importance.png"
    )

    # Visualization grid (only from first split)
    sample_imgs = test_images[:9]
    grid_data = []

    for img_path in sample_imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        dets = detector.run(img)
        vis_det = detector._results_to_vis(dets)
        grid_data.append((img, vis_det))

    if grid_data:
        create_detection_grid(
            grid_data,
            class_names=class_names,
            cols=3,
            save_path=results_dir / "detection_grid.png"
        )

    print(f"\nAll results saved to {results_dir}")
    return all_map_results


if __name__ == "__main__":
    run_full_evaluation()