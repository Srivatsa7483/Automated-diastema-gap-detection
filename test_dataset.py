import csv
import cv2
import json
import numpy as np
from pathlib import Path

MANIFEST_PATH = Path("data/metadata/dataset_manifest.csv")
RAW_LABELLED_DIR = Path("data/raw/labelled")
RAW_UNLABELLED_DIR = Path("data/raw/unlabelled/benchmarking_dataset/frontal")
PSEUDO_DIR = Path("data/annotations/pseudo_labels")
VERIFIED_DIR = Path("data/annotations/verified_pseudo_labels")

with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    cases = list(reader)

usable_cases = [r for r in cases if r["label_status"] in ["MANUALLY_VERIFIED", "AUTO_GOOD", "AUTO_ACCEPTABLE"]]
print(f"Total usable cases: {len(usable_cases)}")

for idx, case in enumerate(usable_cases):
    img_id = case["image_id"]
    source_ds = case["source_dataset"]
    source_file = case["source_file"]
    label_status = case["label_status"]
    
    if source_ds == "project_ground_truth":
        img_path = RAW_LABELLED_DIR / source_file
    else:
        img_path = RAW_UNLABELLED_DIR / source_file
        
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"[{idx}] Failed to load image: {img_path}")
        continue
        
    mask_folder = VERIFIED_DIR if label_status == "MANUALLY_VERIFIED" else PSEUDO_DIR
    json_file = mask_folder / f"{img_id}_annotation.json"
    
    if not json_file.exists():
        print(f"[{idx}] JSON file does not exist: {json_file}")
        continue
        
    with open(json_file, "r") as f:
        ann_data = json.load(f)
        
    mask_l_file = ann_data["mask_left_file"]
    mask_r_file = ann_data["mask_right_file"]
    
    mask_l_path = mask_folder / mask_l_file
    mask_r_path = mask_folder / mask_r_file
    
    mask_L = cv2.imread(str(mask_l_path), cv2.IMREAD_GRAYSCALE)
    mask_R = cv2.imread(str(mask_r_path), cv2.IMREAD_GRAYSCALE)
    
    if mask_L is None or mask_R is None:
        print(f"[{idx}] Failed to load masks for {img_id}")
    else:
        print(f"[{idx}] Loaded successfully: {img_id}")
