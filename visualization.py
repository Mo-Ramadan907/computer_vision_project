from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns


CLASS_COLORS_BGR = [
    (0, 0, 220),
    (0, 165, 255),
    (0, 220, 0),
    (255, 0, 0),
    (180, 0, 180),
    (0, 220, 220),
    (220, 220, 0),
    (128, 128, 0),
    (0, 128, 255),
    (128, 0, 0),
]


def draw_detections(image, detections, class_names=None, show_conf=True, line_thickness=2):
    vis = image.copy()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        class_id = det.get("class_id", 0)
        color = CLASS_COLORS_BGR[class_id % len(CLASS_COLORS_BGR)]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, line_thickness)

        label = det.get("label") or (class_names[class_id] if class_names else str(class_id))
        if show_conf and "conf" in det:
            label = f"{label} {det['conf']:.2f}"

        xgb_label = det.get("xgb_label")
        if xgb_label:
            label = f"YOLO:{label} | XGB:{xgb_label}"

        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        label_y = max(y1 - 5, th + 5)
        cv2.rectangle(vis, (x1, label_y - th - baseline), (x1 + tw, label_y + baseline), color, -1)
        cv2.putText(vis, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    return vis


def show_image(image, title="", save_path=None):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(rgb)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Image saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_feature_importance(model, feature_names=None, top_n=30, save_path=None):
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1][:top_n]

    names = (
        [feature_names[i] for i in indices]
        if feature_names
        else [f"feat_{i}" for i in indices]
    )
    values = importance[indices]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(values)))
    bars = ax.barh(range(len(values)), values[::-1], color=colors[::-1])

    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(names[::-1], fontsize=9)
    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title(f"XGBoost Top {top_n} Feature Importances")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_class_distribution(labels, class_names=None, title="Class Distribution", save_path=None):
    unique, counts = np.unique(labels, return_counts=True)
    names = [class_names[u] if class_names else str(u) for u in unique]

    fig, ax = plt.subplots(figsize=(max(6, len(unique)), 5))
    bars = ax.bar(names, counts, color=plt.cm.tab10(np.linspace(0, 1, len(unique))))
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(count), ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_precision_recall(y_true, y_scores, class_names=None, save_path=None):
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import average_precision_score

    num_classes = y_scores.shape[1]
    classes = list(range(num_classes))
    y_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i in classes:
        prec, rec, _ = precision_recall_curve_safe(y_bin[:, i], y_scores[:, i])
        ap = average_precision_score(y_bin[:, i], y_scores[:, i])
        name = class_names[i] if class_names else f"Class {i}"
        ax.plot(rec, prec, label=f"{name} (AP={ap:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def precision_recall_curve_safe(y_true, y_score):
    from sklearn.metrics import precision_recall_curve
    try:
        prec, rec, thresh = precision_recall_curve(y_true, y_score)
        return prec, rec, thresh
    except Exception:
        return np.array([0, 1]), np.array([1, 0]), np.array([0.5])


def create_detection_grid(images_with_detections, class_names=None, cols=3, save_path=None):
    n = len(images_with_detections)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).reshape(-1)

    for i, (img, dets) in enumerate(images_with_detections):
        annotated = draw_detections(img, dets, class_names=class_names)
        axes[i].imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        axes[i].axis("off")

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Detection grid saved to {save_path}")
    else:
        plt.show()
    plt.close()
