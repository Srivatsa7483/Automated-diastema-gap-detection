"""
Dataset Preprocessing Runner.
Preprocesses both ground-truth cases and the extracted Zenodo Benchmarking Dataset images.
Applies LAB-CLAHE enhancement and edge-preserving bilateral filtering.
Saves preprocessed outputs and coordinate metadata to data/processed/.
"""
import os
import csv
import json
import cv2
from pathlib import Path
from preprocessing.preprocess import preprocess_intraoral_image

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
RAW_LABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def run_preprocessing():
    print("=" * 60)
    print("  RUNNING BATCH PREPROCESSING PIPELINE (CLAHE + BILATERAL)")
    print("=" * 60)

    if not MANIFEST_PATH.exists():
        print(f"Error: Manifest not found at {MANIFEST_PATH}")
        return

    processed_count = 0

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["image_id"]
            source_ds = row["source_dataset"]
            source_file = row["source_file"]
            status = row["label_status"]

            # Locate the raw image file
            if source_ds == "project_ground_truth":
                img_path = RAW_LABELLED_DIR / source_file
                dest_subfolder = "test"  # Keep ground-truth cases separate in test split
            else:
                img_path = RAW_UNLABELLED_DIR / source_file
                dest_subfolder = "train"  # Benchmarking dataset as train/validation source

            if not img_path.exists():
                print(f"Warning: Raw image not found: {img_path}")
                continue

            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"Error reading image: {img_path}")
                continue

            # Preprocess
            processed_img, metadata = preprocess_intraoral_image(
                img,
                target_size=(640, 640),
                apply_clahe=True,
                apply_denoise=True
            )

            # Define destination paths
            dest_dir = PROCESSED_DIR / dest_subfolder
            dest_dir.mkdir(parents=True, exist_ok=True)

            dest_img_path = dest_dir / f"{img_id}_preprocessed.jpg"
            dest_meta_path = dest_dir / f"{img_id}_metadata.json"

            # Save processed image & metadata
            cv2.imwrite(str(dest_img_path), processed_img)
            with open(dest_meta_path, "w", encoding="utf-8") as mf:
                json.dump(metadata, mf, indent=4)

            processed_count += 1
            print(f"  [{processed_count:02d}] Preprocessed: {img_id} -> {dest_subfolder}/{dest_img_path.name}")

    print("=" * 60)
    print(f"Preprocessing completed successfully! Processed {processed_count} images.")
    print("=" * 60)


if __name__ == "__main__":
    run_preprocessing()
