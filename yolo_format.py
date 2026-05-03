import shutil
import random
from pathlib import Path


def split_mixed_yolo_dataset(
    dataset_dir,
    output_dir,
    train_ratio=0.8,
    seed=42
):
    random.seed(seed)

    dataset_dir = Path(dataset_dir).resolve()
    output_dir = Path(output_dir).resolve()

    print(f"\nDataset directory: {dataset_dir}")

    if not dataset_dir.exists():
        print("ERROR: Dataset path does not exist!")
        return

    all_files = list(dataset_dir.glob("*"))
    print(f"Total files found in folder: {len(all_files)}")
    print("Sample files:", [f.name for f in all_files[:10]])

    for split in ["train", "val"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    image_extensions = ["*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"]

    image_files = []
    for ext in image_extensions:
        image_files.extend(dataset_dir.glob(ext))

    image_files = list(set(image_files))
    image_files.sort()

    print(f"\nTotal images found: {len(image_files)}")

    if len(image_files) == 0:
        print("No images found! Check path or extensions.")
        return

    random.shuffle(image_files)

    split_index = int(len(image_files) * train_ratio)
    train_files = image_files[:split_index]
    val_files = image_files[split_index:]

    print(f"Train: {len(train_files)}, Val: {len(val_files)}")

    missing_labels = 0

    def process_files(file_list, split):
        nonlocal missing_labels

        for img_path in file_list:
            label_path = dataset_dir / (img_path.stem + ".txt")

            if not label_path.exists():
                missing_labels += 1
                print(f"Missing label for: {img_path.name}")
                continue

            shutil.copy(img_path, output_dir / "images" / split / img_path.name)
            shutil.copy(label_path, output_dir / "labels" / split / label_path.name)

    process_files(train_files, "train")
    process_files(val_files, "val")

    print("\nDataset split completed!")
    print(f"Missing labels skipped: {missing_labels}")
    print(f"Output saved to: {output_dir}")


if __name__ == "__main__":
    split_mixed_yolo_dataset(
        dataset_dir="/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset2/ts/ts",
        output_dir="/home/mo/faculty_study/4.2-grade/computer_vision/v7_traffic/dataset_split",
        train_ratio=0.8
    )
