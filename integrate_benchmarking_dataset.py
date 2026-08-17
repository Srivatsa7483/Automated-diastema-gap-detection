"""
Dataset Integration Script — Benchmarking Dataset
Extracts 40 frontal-view images from ZIP and builds dataset manifest.
Does NOT modify original ZIP or ground-truth measurement cases.
"""
import sys
import os
import json
import zipfile
import csv
from pathlib import Path
from io import BytesIO

PROJECT_ROOT = Path(__file__).parent.resolve()
ZIP_PATH = Path("C:/Users/sanyu/Downloads/Benchmarking Dataset.zip")
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MANIFEST_PATH = METADATA_DIR / "dataset_manifest.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

GROUND_TRUTH_CASES = [
    {"image_id": "case_01_3mm", "ground_truth_gap_mm": 3.0, "source_file": "case_01_3mm.jpg"},
    {"image_id": "case_02_1mm", "ground_truth_gap_mm": 1.0, "source_file": "case_02_1mm.jpg"},
    {"image_id": "case_03_2mm", "ground_truth_gap_mm": 2.0, "source_file": "case_03_2mm.jpg"},
    {"image_id": "case_04_2_5mm", "ground_truth_gap_mm": 2.5, "source_file": "case_04_2_5mm.jpg"},
]

TARGET_FRONTAL_COUNT = 40

def extract_frontal_images():
    print("=" * 55)
    print("  BENCHMARKING DATASET — IMAGE EXTRACTION")
    print("=" * 55)
    print(f"ZIP source: {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024**2):.1f} MB)")

    manifest_rows = []

    # 1. Add ground-truth cases first
    for case in GROUND_TRUTH_CASES:
        manifest_rows.append({
            "image_id": case["image_id"],
            "source_dataset": "project_ground_truth",
            "source_file": case["source_file"],
            "view_type": "frontal_intraoral",
            "width": "",
            "height": "",
            "label_status": "ground_truth_measurement",
            "measurement_available": "true",
            "measurement_mm": case["ground_truth_gap_mm"],
            "segmentation_available": "true",
            "selected_for_prototype": "true",
            "notes": "Original 4 project ground-truth cases. DO NOT modify."
        })

    # 2. Extract frontal images from ZIP
    print(f"\nExtracting up to {TARGET_FRONTAL_COUNT} frontal-view images...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        all_entries = zf.namelist()
        frontal_entries = [
            e for e in all_entries
            if "frontalView" in e and e.lower().endswith(".jpg")
        ]

        print(f"Total frontalView JPGs available in ZIP: {len(frontal_entries)}")
        selected = frontal_entries[:TARGET_FRONTAL_COUNT]
        print(f"Selected: {len(selected)}")

        for idx, entry in enumerate(selected):
            filename = Path(entry).name
            dest_path = OUTPUT_DIR / filename

            if not dest_path.exists():
                with zf.open(entry) as src:
                    data = src.read()
                with open(dest_path, "wb") as f:
                    f.write(data)

            # Get image dimensions
            try:
                import cv2
                import numpy as np
                arr = np.frombuffer(data if not dest_path.exists() else open(dest_path, "rb").read(), np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                h, w = img.shape[:2] if img is not None else ("", "")
            except Exception:
                h, w = "", ""

            img_id = f"benchmarking_{idx+1:03d}"
            manifest_rows.append({
                "image_id": img_id,
                "source_dataset": "zenodo_benchmarking_dataset",
                "source_file": filename,
                "view_type": "frontal_intraoral",
                "width": w,
                "height": h,
                "label_status": "unlabelled",
                "measurement_available": "false",
                "measurement_mm": "",
                "segmentation_available": "false",
                "selected_for_prototype": "true",
                "notes": "Selected frontal-view intraoral image. COCO annotations available (tooth bounding boxes, category D/d). No diastema mm measurement."
            })
            print(f"  [{idx+1:02d}/{len(selected)}] Extracted: {filename}")

    return manifest_rows


def write_manifest(rows):
    fieldnames = [
        "image_id", "source_dataset", "source_file", "view_type",
        "width", "height", "label_status", "measurement_available",
        "measurement_mm", "segmentation_available", "selected_for_prototype", "notes"
    ]
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nDataset manifest written: {MANIFEST_PATH} ({len(rows)} rows)")


if __name__ == "__main__":
    rows = extract_frontal_images()
    write_manifest(rows)

    print("\n" + "=" * 55)
    print("DATASET INTEGRATION SUMMARY")
    print("=" * 55)
    gt = [r for r in rows if r["label_status"] == "ground_truth_measurement"]
    ul = [r for r in rows if r["label_status"] == "unlabelled"]
    print(f"  Ground-truth measurement cases : {len(gt)}")
    print(f"  Unlabelled frontal images      : {len(ul)}")
    print(f"  Total manifest rows            : {len(rows)}")
    print(f"  Manifest path                  : {MANIFEST_PATH}")
    print(f"  Frontal images extracted to    : {OUTPUT_DIR}")
    print("=" * 55)
