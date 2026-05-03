# Traffic Sign Recognition — Hybrid YOLOv8 + XGBoost Pipeline

A production-grade traffic sign detection and classification system using the ETHZ dataset.
Combines YOLOv8 for object detection with XGBoost for classification via HOG + HSV features.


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
