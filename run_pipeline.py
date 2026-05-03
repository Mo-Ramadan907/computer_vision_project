from pathlib import Path

from dataset import crop_signs_from_yolo
from train_yolo import train_yolo, evaluate_yolo
from train_xgboost import load_cropped_dataset, train_xgboost
from run_evaluation import run_full_evaluation


UNCROPPED_DATASET_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split"
DATASET_YAML = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset.yaml"
CROPPED_DIR = "/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/cropped_dataset"
WEIGHTS_DIR = "weights"
RESULTS_DIR = "results"


def run_full_pipeline(
    dataset_dir=UNCROPPED_DATASET_DIR,
    yaml_path=DATASET_YAML,
    cropped_dir=CROPPED_DIR,
    weights_dir=WEIGHTS_DIR,
    results_dir=RESULTS_DIR,
    model_size="n",
    yolo_epochs=50,
    imgsz=640,
    batch=16,
    xgb_estimators=300,
    xgb_depth=6,
    xgb_lr=0.1,
    crop_size=64,
    use_sift=False,
    filter_method=None,
    device="",
    use_gpu=False,
    skip_crop=False,
    skip_yolo=True,
    skip_xgb=False,
    skip_eval=False,
):
    print("=" * 60)
    print("  Traffic Sign Recognition - Hybrid Pipeline")
    print("=" * 60)

    if not skip_crop:
        print("\n[1/4] Cropping signs from YOLO dataset...")
        crop_signs_from_yolo(
            dataset_dir=dataset_dir,
            yaml_path=yaml_path,
            output_dir=cropped_dir,
            splits=["train", "val", "test"],
        )
    else:
        print("\n[1/4] Skipping crop")

    if not skip_yolo:
        print("\n[2/4] Training YOLOv8...")
        train_yolo(
            data_yaml=yaml_path,
            dataset_dir=dataset_dir if filter_method else None,
            model_size=model_size,
            epochs=yolo_epochs,
            imgsz=imgsz,
            batch=batch,
            output_dir=weights_dir,
            filter_method=filter_method,
            splits=["train", "val", "test"],
            device=device,
        )
    else:
        print("\n[2/4] Skipping YOLO training")

    if not skip_xgb:
        print("\n[3/4] Training XGBoost...")
        filter_for_xgb = None if filter_method == "none" else filter_method
        features, labels, _, label_encoder, bow_extractor = load_cropped_dataset(
            cropped_dir,
            filter_method=filter_for_xgb,
            target_size=(crop_size, crop_size),
            use_sift=use_sift,
        )
        model, scaler, encoder, metrics, test_data = train_xgboost(
            features, labels, label_encoder,
            output_dir=weights_dir,
            n_estimators=xgb_estimators,
            max_depth=xgb_depth,
            learning_rate=xgb_lr,
            use_gpu=use_gpu,
        )

        import numpy as np, joblib
        X_test, y_test, y_pred = test_data
        np.save(Path(weights_dir) / "xgb_test_labels.npy", y_test)
        np.save(Path(weights_dir) / "xgb_test_preds.npy", y_pred)
        if bow_extractor is not None:
            joblib.dump(bow_extractor, Path(weights_dir) / "bow_extractor.pkl")
    else:
        print("\n[3/4] Skipping XGBoost")

    if not skip_eval:
        print("\n[4/4] Evaluating...")
        run_full_evaluation(
            weights_dir=weights_dir,
            dataset_dir=dataset_dir,
            yaml_path=yaml_path,
            results_dir=results_dir,
            filter_method=None if filter_method == "none" else filter_method,
            splits=["train", "val", "test"],
        )
    else:
        print("\n[4/4] Skipping evaluation")

    print(f"\nDone.  weights -> {weights_dir}   results -> {results_dir}")


if __name__ == "__main__":
    run_full_pipeline()
