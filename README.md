# Traffic Sign Recognition — Hybrid YOLOv8 + XGBoost Pipeline

A production-grade traffic sign detection and classification system using the ETHZ dataset.
Combines YOLOv8 for object detection with XGBoost for classification via HOG + HSV features.

## Project Structure

```
traffic_sign_recognition/
├── configs/
│   └── dataset.yaml          # YOLO dataset config
├── data/
│   ├── raw/                  # Original ETHZ dataset (images + annotations)
│   ├── yolo_format/          # Converted YOLO annotations
│   └── cropped/              # Cropped sign images for XGBoost
├── src/
│   ├── dataset.py            # Dataset loading and YOLO conversion
│   ├── preprocessing.py      # Gaussian/median filtering
│   ├── features.py           # HOG, HSV histogram, optional SIFT
│   ├── train_yolo.py         # YOLOv8 training
│   ├── train_xgboost.py      # XGBoost training
│   ├── inference.py          # Hybrid pipeline inference
│   ├── evaluation.py         # mAP, IoU, F1, confusion matrix
│   └── visualization.py      # Drawing and plotting utilities
├── weights/                  # Saved model weights
├── results/                  # Evaluation outputs, plots
└── README.md
```

## Setup

```bash
pip install ultralytics xgboost scikit-learn opencv-python numpy matplotlib seaborn joblib
```

## ETHZ Dataset

Download from: https://icu.ee.ethz.ch/research/datsets.html
Place images in `data/raw/images/` and annotations in `data/raw/annotations/`

Expected annotation format (CSV or XML per image):
```
filename, x_min, y_min, x_max, y_max, class_id
```

## Workflow

### 1. Convert dataset to YOLO format
```bash
python src/dataset.py --raw_dir data/raw --output_dir data/yolo_format
```

### 2. Train YOLOv8
```bash
python src/train_yolo.py --data configs/dataset.yaml --epochs 50 --imgsz 640
```

### 3. Train XGBoost classifier
```bash
python src/train_xgboost.py --cropped_dir data/cropped --filter gaussian
```

### 4. Run hybrid inference
```bash
python src/inference.py --image path/to/image.jpg --yolo_weights weights/yolo_best.pt --xgb_model weights/xgb_model.pkl
```

### 5. Evaluate full system
```bash
python src/evaluation.py --predictions results/predictions.json --ground_truth data/raw/annotations/
```

## Architecture

```
Full Image
    │
    ▼
YOLOv8 Detection
    │  (bounding boxes + YOLO class)
    ▼
Crop & Preprocess
    │
    ▼
Feature Extraction (HOG + HSV)
    │
    ▼
XGBoost Classification
    │
    ▼
Final Label + Bounding Box
```
