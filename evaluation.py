import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
)


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def compute_iou_matrix(pred_boxes, gt_boxes):
    iou_mat = np.zeros((len(pred_boxes), len(gt_boxes)), dtype=np.float32)
    for i, pred in enumerate(pred_boxes):
        for j, gt in enumerate(gt_boxes):
            iou_mat[i, j] = compute_iou(pred, gt)
    return iou_mat


def match_predictions_to_gt(pred_boxes, pred_scores, gt_boxes, iou_threshold=0.5):
    if not gt_boxes:
        return [0] * len(pred_boxes), 0

    if not pred_boxes:
        return [], len(gt_boxes)

    order = np.argsort(-np.array(pred_scores))
    pred_boxes_sorted = [pred_boxes[i] for i in order]

    iou_mat = compute_iou_matrix(pred_boxes_sorted, gt_boxes)
    matched_gt = set()
    tp = []

    for i in range(len(pred_boxes_sorted)):
        best_iou = 0
        best_j = -1
        for j in range(len(gt_boxes)):
            if j in matched_gt:
                continue
            if iou_mat[i, j] > best_iou:
                best_iou = iou_mat[i, j]
                best_j = j

        if best_iou >= iou_threshold and best_j >= 0:
            tp.append(1)
            matched_gt.add(best_j)
        else:
            tp.append(0)

    return tp, len(gt_boxes)


def compute_ap(tp_list, num_gt, num_pred_total):
    if num_gt == 0:
        return 0.0

    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.arange(1, len(tp_list) + 1) - tp_cumsum

    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
    recalls = tp_cumsum / (num_gt + 1e-8)

    ap = 0.0
    for thresh in np.linspace(0, 1, 11):
        p_at_r = precisions[recalls >= thresh]
        ap += p_at_r.max() if len(p_at_r) > 0 else 0.0
    ap /= 11

    return ap


def compute_map(all_predictions, iou_threshold=0.5):
    class_data = defaultdict(lambda: {"tp": [], "num_gt": 0})

    for pred in all_predictions:
        classes = set(pred["pred_classes"]) | set(pred["gt_classes"])
        for cls in classes:
            cls_pred_boxes = [b for b, c in zip(pred["pred_boxes"], pred["pred_classes"]) if c == cls]
            cls_pred_scores = [s for s, c in zip(pred["pred_scores"], pred["pred_classes"]) if c == cls]
            cls_gt_boxes = [b for b, c in zip(pred["gt_boxes"], pred["gt_classes"]) if c == cls]

            tp, num_gt = match_predictions_to_gt(cls_pred_boxes, cls_pred_scores, cls_gt_boxes, iou_threshold)
            class_data[cls]["tp"].extend(tp)
            class_data[cls]["num_gt"] += num_gt

    aps = {}
    for cls, data in class_data.items():
        aps[cls] = compute_ap(data["tp"], data["num_gt"], len(data["tp"]))

    mean_ap = np.mean(list(aps.values())) if aps else 0.0
    return {"per_class_ap": aps, "mAP": mean_ap}


def evaluate_classifier(y_true, y_pred, class_names=None, save_dir=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy:  {acc:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    if save_dir:
        save_confusion_matrix(cm, class_names, Path(save_dir) / "confusion_matrix.png")

    return {"accuracy": acc, "f1_weighted": f1, "confusion_matrix": cm.tolist()}


def save_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def compare_classifiers(yolo_preds, xgb_preds, ground_truth, class_names=None, save_dir=None):
    yolo_acc = accuracy_score(ground_truth, yolo_preds)
    xgb_acc = accuracy_score(ground_truth, xgb_preds)
    yolo_f1 = f1_score(ground_truth, yolo_preds, average="weighted")
    xgb_f1 = f1_score(ground_truth, xgb_preds, average="weighted")

    print("\n--- YOLO vs XGBoost Classification Comparison ---")
    print(f"{'Metric':<20} {'YOLO':>10} {'XGBoost':>10}")
    print("-" * 42)
    print(f"{'Accuracy':<20} {yolo_acc:>10.4f} {xgb_acc:>10.4f}")
    print(f"{'F1 (weighted)':<20} {yolo_f1:>10.4f} {xgb_f1:>10.4f}")

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        _plot_comparison(
            yolo_acc, xgb_acc, yolo_f1, xgb_f1,
            save_path=save_dir / "classifier_comparison.png"
        )

    return {
        "yolo": {"accuracy": yolo_acc, "f1": yolo_f1},
        "xgboost": {"accuracy": xgb_acc, "f1": xgb_f1},
    }


def _plot_comparison(yolo_acc, xgb_acc, yolo_f1, xgb_f1, save_path):
    metrics = ["Accuracy", "F1 Score (weighted)"]
    yolo_vals = [yolo_acc, yolo_f1]
    xgb_vals = [xgb_acc, xgb_f1]

    x = np.arange(len(metrics))
    width = 0.3

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width/2, yolo_vals, width, label="YOLOv8", color="#4C72B0")
    ax.bar(x + width/2, xgb_vals, width, label="XGBoost", color="#DD8452")

    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score")
    ax.set_title("YOLO vs XGBoost Classification Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for rect in ax.patches:
        ax.annotate(
            f"{rect.get_height():.3f}",
            (rect.get_x() + rect.get_width() / 2, rect.get_height()),
            ha="center", va="bottom", fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {save_path}")
