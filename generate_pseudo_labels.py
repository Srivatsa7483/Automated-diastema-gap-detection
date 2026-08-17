"""
Pseudo-Label Generator for Benchmarking Dataset (Optimized with Fast Resize).
Generates initial tooth segmentation masks for all 40 unlabelled frontal images.
Uses GrabCut run on downsampled images (max dim 800) and scales result back
to raw dimensions to run in seconds.
"""
import os
import csv
import json
import cv2
import numpy as np
from pathlib import Path
from annotation.sam2_assistance import SAM2AnnotationAssistant

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
PSEUDO_LABEL_DIR = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels"

PSEUDO_LABEL_DIR.mkdir(parents=True, exist_ok=True)


def generate_pseudo_labels():
    print("=" * 65)
    print("  GENERATING INITIAL TOOTH PSEUDO-LABELS FOR BENCHMARKING IMAGES (FAST)")
    print("=" * 65)

    if not MANIFEST_PATH.exists():
        print(f"Error: Manifest not found at {MANIFEST_PATH}")
        return

    assistant = SAM2AnnotationAssistant(use_sam2_model=False)
    processed_count = 0

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["label_status"] != "unlabelled":
                continue

            img_id = row["image_id"]
            source_file = row["source_file"]
            img_path = RAW_UNLABELLED_DIR / source_file

            if not img_path.exists():
                continue

            # Read image
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # Define default central incisor prompt boxes in the middle of the frontal view
            box_left = (float(w * 0.15), float(h * 0.15), float(w * 0.47), float(h * 0.85))
            box_right = (float(w * 0.53), float(h * 0.15), float(w * 0.85), float(h * 0.85))

            # Optimization: Resize to max_dim 800 for fast GrabCut, then upscale mask
            max_dim = 800
            scale = min(max_dim / w, max_dim / h)

            if scale < 1.0:
                new_w, new_h = int(w * scale), int(h * scale)
                img_small = cv2.resize(img, (new_w, new_h))
                
                box_left_small = (box_left[0] * scale, box_left[1] * scale, box_left[2] * scale, box_left[3] * scale)
                box_right_small = (box_right[0] * scale, box_right[1] * scale, box_right[2] * scale, box_right[3] * scale)
                
                mask_L_small = assistant.generate_mask_from_box(img_small, box_left_small)
                mask_R_small = assistant.generate_mask_from_box(img_small, box_right_small)
                
                mask_L = cv2.resize(mask_L_small, (w, h), interpolation=cv2.INTER_NEAREST)
                mask_R = cv2.resize(mask_R_small, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                mask_L = assistant.generate_mask_from_box(img, box_left)
                mask_R = assistant.generate_mask_from_box(img, box_right)

            # Save pseudo-masks and JSON metadata
            dest_mask_L_name = f"{img_id}_tooth_left.png"
            dest_mask_R_name = f"{img_id}_tooth_right.png"

            cv2.imwrite(str(PSEUDO_LABEL_DIR / dest_mask_L_name), mask_L)
            cv2.imwrite(str(PSEUDO_LABEL_DIR / dest_mask_R_name), mask_R)

            meta_data = {
                "image_id": img_id,
                "image_name": source_file,
                "box_left": list(box_left),
                "box_right": list(box_right),
                "mask_left_file": dest_mask_L_name,
                "mask_right_file": dest_mask_R_name,
                "status": "pseudo_labelled",
                "quality_status": "unverified"
            }

            meta_path = PSEUDO_LABEL_DIR / f"{img_id}_annotation.json"
            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta_data, mf, indent=4)

            processed_count += 1
            print(f"  [{processed_count:02d}] Pseudo-labeled (Fast): {img_id} ({source_file})")

    print("=" * 65)
    print(f"Pseudo-labeling completed! Generated masks and metadata for {processed_count} images.")
    print(f"Pseudo-labels saved in: {PSEUDO_LABEL_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    generate_pseudo_labels()
