import time
from pathlib import Path
from dataclasses import dataclass

import cv2
import joblib
import numpy as np
from ultralytics import YOLO

from preprocessing import prepare_crop
from features import extract_features
from visualization import draw_detections, show_image
from evaluation import compute_iou


WEIGHTS_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/traffic_sign_recognition/weights"


@dataclass
class Detection:
    label: str
    confidence: float


class HybridDetector:
    def __init__(
        self,
        yolo_weights,
        xgb_model_path,
        scaler_path,
        encoder_path,
        bow_extractor_path=None,
        filter_method="gaussian",
        target_size=(64, 64),
        conf_threshold=0.25,
        iou_threshold=0.45,
        device="",
    ):
        self.yolo = YOLO(yolo_weights)
        self.yolo.overrides["device"] = device

        self.xgb = joblib.load(xgb_model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(encoder_path)

        self.bow_extractor = None
        if bow_extractor_path and Path(bow_extractor_path).exists():
            self.bow_extractor = joblib.load(bow_extractor_path)

        self.filter_method = filter_method
        self.target_size = target_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        self.yolo_class_names = self.yolo.names

    def detect(self, image):
        results = self.yolo(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu())
            class_id = int(box.cls[0].cpu())
            detections.append({
                "box": (x1, y1, x2, y2),
                "conf": conf,
                "yolo_class_id": class_id,
                "yolo_label": self.yolo_class_names[class_id],
            })

        return detections

    def classify_crop(self, crop):
        processed = prepare_crop(
            crop,
            filter_method=self.filter_method,
            target_size=self.target_size,
        )

        use_sift = self.bow_extractor is not None
        features = extract_features(processed, use_sift=use_sift, bow_extractor=self.bow_extractor)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        pred_id = self.xgb.predict(features_scaled)[0]
        probs = self.xgb.predict_proba(features_scaled)[0]
        label = self.label_encoder.inverse_transform([pred_id])[0]

        return label, probs

    def run(self, image):
        h, w = image.shape[:2]
        detections = self.detect(image)
        results = []

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue

            crop = image[y1:y2, x1:x2]
            xgb_label, xgb_probs = self.classify_crop(crop)

            results.append({
                "box": (x1, y1, x2, y2),
                "conf": det["conf"],
                "yolo_label": det["yolo_label"],
                "yolo_class_id": det["yolo_class_id"],
                "xgb_label": xgb_label,
                "xgb_probs": xgb_probs.tolist(),
            })

        return results

    def run_batch(self, image_paths, save_dir=None):
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)

        all_results = []
        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Warning: could not load {img_path}")
                continue

            t0 = time.perf_counter()
            results = self.run(img)
            elapsed = time.perf_counter() - t0

            print(f"{Path(img_path).name}: {len(results)} detections in {elapsed*1000:.1f}ms")

            if save_dir:
                vis_dets = self._results_to_vis(results)
                annotated = draw_detections(img, vis_dets)
                out_path = Path(save_dir) / Path(img_path).name
                cv2.imwrite(str(out_path), annotated)

            all_results.append((img_path, results))

        return all_results

    def _results_to_vis(self, results):
        return [
            {
                "box": r["box"],
                "class_id": r["yolo_class_id"],
                "label": r["yolo_label"],
                "conf": r["conf"],
                "xgb_label": r["xgb_label"],
            }
            for r in results
        ]

    def evaluate_on_annotations(self, image_paths, ground_truth_boxes, ground_truth_classes,
                                 iou_threshold=0.5):
        from evaluation import compute_iou_matrix

        all_eval_data = []
        yolo_cls_preds, xgb_cls_preds, cls_gt = [], [], []

        for i, img_path in enumerate(image_paths):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            results = self.run(img)

            pred_boxes = [r["box"] for r in results]
            pred_scores = [r["conf"] for r in results]
            pred_yolo_cls = [r["yolo_class_id"] for r in results]
            pred_xgb_cls = [r["xgb_label"] for r in results]

            gt_boxes = ground_truth_boxes[i]
            gt_classes = ground_truth_classes[i]

            all_eval_data.append({
                "pred_boxes": pred_boxes,
                "pred_scores": pred_scores,
                "pred_classes": pred_yolo_cls,
                "gt_boxes": gt_boxes,
                "gt_classes": gt_classes,
            })

            if pred_boxes and gt_boxes:
                iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
                for j in range(len(pred_boxes)):
                    best_gt = np.argmax(iou_mat[j])
                    if iou_mat[j, best_gt] >= iou_threshold:
                        yolo_cls_preds.append(pred_yolo_cls[j])
                        xgb_cls_preds.append(pred_xgb_cls[j])
                        cls_gt.append(gt_classes[best_gt])

        return all_eval_data, yolo_cls_preds, xgb_cls_preds, cls_gt


def load_detector(weights_dir=WEIGHTS_DIR, **kwargs):
    weights_dir = Path(weights_dir)
    return HybridDetector(
        yolo_weights=weights_dir / "yolo_best.pt",
        xgb_model_path=weights_dir / "xgb_model.pkl",
        scaler_path=weights_dir / "xgb_scaler.pkl",
        encoder_path=weights_dir / "xgb_label_encoder.pkl",
        bow_extractor_path=weights_dir / "bow_extractor.pkl",
        **kwargs,
    )


def load_models(weights_dir=WEIGHTS_DIR, filter_method="gaussian"):
    global _detector
    _detector = load_detector(
        weights_dir=weights_dir,
        filter_method=filter_method,
        conf_threshold=0.25,
        iou_threshold=0.45,
    )
    print("Models loaded successfully.")


def run_inference(frame, filter_method="gaussian"):
    global _detector
    if _detector is None:
        load_models(filter_method=filter_method)

    results = _detector.run(frame)
    vis_dets = _detector._results_to_vis(results)
    annotated = draw_detections(frame, vis_dets)

    detections = []
    for r in results:
        label = f"YOLO:{r['yolo_label']} | XGB:{r['xgb_label']}"
        detections.append(Detection(label=label, confidence=r["conf"]))

    return annotated, detections


_detector = None


if __name__ == "__main__":
    detector = load_detector()

    test_image = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split/images/test"
    test_path = Path(test_image)

    if test_path.is_dir():
        img_paths = list(test_path.glob("*.jpg")) + list(test_path.glob("*.png"))
        if img_paths:
            detector.run_batch(img_paths[:5])
    elif test_path.exists():
        img = cv2.imread(str(test_path))
        if img is not None:
            results = detector.run(img)
            print(f"\n{len(results)} detections:")
            for r in results:
                print(f"  Box: {r['box']} | YOLO: {r['yolo_label']} ({r['conf']:.2f}) | XGB: {r['xgb_label']}")
