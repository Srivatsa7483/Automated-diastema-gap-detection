"""
Prepares Dataset v2 from the Zenodo Benchmarking Dataset.
Extracts all 56 frontal images, converts their COCO annotations to YOLO format,
organizes them into standard train/val/test folders, and creates detection_dataset_v2.csv.
"""
import os
import json
import zipfile
import csv
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
ZIP_PATH = Path("C:/Users/sanyu/Downloads/Benchmarking Dataset.zip")
DATASET_V2_DIR = PROJECT_ROOT / "data" / "annotations" / "detection" / "dataset_v2"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MANIFEST_V2_PATH = METADATA_DIR / "detection_dataset_v2.csv"
YAML_PATH = PROJECT_ROOT / "data" / "annotations" / "detection" / "diastema_dataset_v2.yaml"

def coco_bbox_to_yolo(bbox, img_w, img_h):
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return cx, cy, nw, nh

def prepare_v2():
    print("=" * 60)
    print("  PREPARING DETECTION DATASET V2")
    print("=" * 60)
    
    # Reset dataset directories
    if DATASET_V2_DIR.exists():
        shutil.rmtree(DATASET_V2_DIR)
        
    for folder in ["images/train", "images/val", "images/test", "labels/train", "labels/val", "labels/test"]:
        (DATASET_V2_DIR / folder).mkdir(parents=True, exist_ok=True)
        
    zf = zipfile.ZipFile(ZIP_PATH, "r")
    
    manifest_rows = []
    
    # Original splits in the zip file
    coco_splits = {
        "train": "train",
        "valid": "val",  # map 'valid' in zip to standard 'val' split for YOLO
        "test": "test"
    }
    
    extracted_count = 0
    positive_count = 0
    total_bboxes = 0
    
    for split_in_zip, standard_split in coco_splits.items():
        json_path = f"Benchmarking Dataset/{split_in_zip}/coco/{split_in_zip}.json"
        with zf.open(json_path) as f:
            coco = json.load(f)
            
        # Build image_id → metadata lookup
        img_lookup = {img["id"]: img for img in coco["images"]}
        
        # Build image_id → annotations lookup
        ann_lookup = {}
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            ann_lookup.setdefault(img_id, []).append(ann)
            
        # Filter frontal-view images
        for img_meta in coco["images"]:
            fname = img_meta["file_name"]
            if "frontal" not in fname.lower():
                continue
                
            img_id = img_meta["id"]
            img_w = img_meta.get("width", 1)
            img_h = img_meta.get("height", 1)
            anns = ann_lookup.get(img_id, [])
            
            # Find the path in the ZIP
            zip_image_entry = f"Benchmarking Dataset/{split_in_zip}/images/{fname}"
            
            # Extract image
            img_dest = DATASET_V2_DIR / "images" / standard_split / fname
            with zf.open(zip_image_entry) as src:
                with open(img_dest, "wb") as dst:
                    dst.write(src.read())
                    
            # Convert annotations
            lines = []
            for ann in anns:
                # Map category: D=1 → class 0, d=2 → class 1
                cls_id = ann["category_id"] - 1
                cx, cy, nw, nh = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
                cx = max(0.0, min(1.0, cx))
                cy = max(0.0, min(1.0, cy))
                nw = max(0.001, min(1.0, nw))
                nh = max(0.001, min(1.0, nh))
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                total_bboxes += 1
                
            # Save label file
            label_stem = Path(fname).stem
            label_dest = DATASET_V2_DIR / "labels" / standard_split / f"{label_stem}.txt"
            with open(label_dest, "w") as f_lbl:
                f_lbl.write("\n".join(lines))
                
            is_positive = len(anns) > 0
            if is_positive:
                positive_count += 1
                
            extracted_count += 1
            manifest_rows.append({
                "image_id": f"benchmarking_v2_{extracted_count:03d}",
                "file_name": fname,
                "split": standard_split,
                "is_positive": str(is_positive).lower(),
                "num_bboxes": len(anns),
                "width": img_w,
                "height": img_h,
                "notes": f"Extracted from split {split_in_zip} in Zip file."
            })
            
    # Write CSV manifest
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_V2_PATH, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=["image_id", "file_name", "split", "is_positive", "num_bboxes", "width", "height", "notes"])
        writer.writeheader()
        writer.writerows(manifest_rows)
        
    print(f"Created manifest: {MANIFEST_V2_PATH}")
    print(f"Total frontal images extracted: {extracted_count}")
    print(f"Total positive images: {positive_count}")
    print(f"Total background images: {extracted_count - positive_count}")
    print(f"Total bboxes: {total_bboxes}")
    
    # Write YAML config for YOLO/RT-DETR
    yaml_content = f"""# YOLO Dataset Config — Benchmarking Dataset v2 (Frontal View Diastema)
# Auto-generated by prepare_dataset_v2.py

path: {DATASET_V2_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: diastema
  1: minor_gap
"""
    with open(YAML_PATH, "w") as f_yaml:
        f_yaml.write(yaml_content)
    print(f"Created YAML config: {YAML_PATH}")

if __name__ == "__main__":
    prepare_v2()
