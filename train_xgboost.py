import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report

from preprocessing import prepare_crop
from features import extract_features, build_sift_vocabulary


CROPPED_DATASET_DIR = Path("/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/cropped_dataset")
WEIGHTS_DIR = "weights"


def _detect_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _parse_roi_value(roi_val):
    if pd.isna(roi_val) or roi_val == "":
        return None
    if isinstance(roi_val, str) and "," in roi_val:
        try:
            coords = [int(float(x.strip())) for x in roi_val.split(",")]
            return coords if len(coords) == 4 else None
        except ValueError:
            return None
    return None


def _get_roi_from_row(row, df):
    roi_str = _detect_column(df, ["roi", "ROI", "bbox", "box", "Bbox"])
    if roi_str and roi_str in df.columns:
        parsed = _parse_roi_value(row[roi_str])
        if parsed:
            return parsed

    coord_sets = [
        ["x1", "y1", "x2", "y2"],
        ["x_min", "y_min", "x_max", "y_max"],
        ["xmin", "ymin", "xmax", "ymax"],
        ["x", "y", "w", "h"],
        ["left", "top", "right", "bottom"],
    ]
    for cols in coord_sets:
        if all(c in df.columns for c in cols):
            try:
                return [int(float(row[c])) for c in cols]
            except (ValueError, TypeError):
                continue
    return None


def load_cropped_dataset(
    cropped_dir=CROPPED_DATASET_DIR,
    filter_method="gaussian",
    target_size=(64, 64),
    use_sift=False,
):
    cropped_dir = Path(cropped_dir)
    csv_file = cropped_dir / "Train.csv"

    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    df = pd.read_csv(csv_file)

    path_col = _detect_column(df, ["image_path", "Path", "filename", "img_path", "Image", "image"])
    class_col = _detect_column(df, ["class", "label", "class_id", "ClassId", "ClassId", "type"])

    if path_col is None:
        raise ValueError(f"Could not detect image path column in {csv_file}. Columns: {list(df.columns)}")
    if class_col is None:
        raise ValueError(f"Could not detect class column in {csv_file}. Columns: {list(df.columns)}")

    images, labels = [], []
    missing = 0

    for _, row in df.iterrows():
        raw_path = row[path_col]
        img_path = Path(raw_path)

        if not img_path.is_absolute():
            resolved = cropped_dir / "Train" / img_path
            if not resolved.exists():
                resolved = cropped_dir / img_path
            if not resolved.exists():
                resolved = cropped_dir / "Train" / img_path.name
            img_path = resolved

        if not img_path.exists():
            missing += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            missing += 1
            continue

        roi = _get_roi_from_row(row, df)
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

    print(f"Loaded {len(images)} samples (missing: {missing})")

    if not images:
        raise RuntimeError("No images could be loaded from the dataset.")

    bow_extractor = None
    if use_sift:
        print("Building SIFT vocabulary...")
        _, bow_extractor = build_sift_vocabulary(images, vocab_size=64)

    print("Extracting features...")
    feature_list = [
        extract_features(img, use_sift=use_sift, bow_extractor=bow_extractor)
        for img in images
    ]
    features = np.array(feature_list, dtype=np.float32)

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    return features, encoded_labels, labels, label_encoder, bow_extractor


def train_xgboost(
    features,
    labels,
    label_encoder,
    output_dir=WEIGHTS_DIR,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    use_gpu=False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    num_classes = len(np.unique(labels))
    tree_method = "gpu_hist" if use_gpu else "hist"

    model_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "tree_method": tree_method,
        "eval_metric": "mlogloss",
        "early_stopping_rounds": 20,
        "random_state": 42,
    }

    if num_classes > 2:
        model_params["objective"] = "multi:softprob"
        model_params["num_class"] = num_classes
    else:
        model_params["objective"] = "binary:logistic"

    model = xgb.XGBClassifier(**model_params)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_scaled, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print("\n--- XGBoost Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    model_path = output_dir / "xgb_model.pkl"
    scaler_path = output_dir / "xgb_scaler.pkl"
    encoder_path = output_dir / "xgb_label_encoder.pkl"

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(label_encoder, encoder_path)

    metrics = {
        "accuracy": accuracy,
        "f1_weighted": f1,
        "best_iteration": model.best_iteration,
        "num_classes": num_classes,
        "feature_dim": features.shape[1],
    }

    metrics_path = output_dir / "xgb_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")

    return model, scaler, label_encoder, metrics, (X_test_scaled, y_test, y_pred)


if __name__ == "__main__":
    features, labels, raw_labels, label_encoder, bow_extractor = load_cropped_dataset()

    model, scaler, encoder, metrics, test_data = train_xgboost(
        features, labels, label_encoder
    )

    if bow_extractor is not None:
        joblib.dump(bow_extractor, Path(WEIGHTS_DIR) / "bow_extractor.pkl")

    X_test, y_test, y_pred = test_data
    np.save(Path(WEIGHTS_DIR) / "xgb_test_labels.npy", y_test)
    np.save(Path(WEIGHTS_DIR) / "xgb_test_preds.npy", y_pred)

    print("\nTraining complete.")
