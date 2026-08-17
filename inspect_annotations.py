"""
Annotation inspection script.
Collects stats on existing YOLO annotations:
- image paths
- label paths
- class IDs
- bounding-box coordinates
- image dimensions
- number of annotated objects
- class distribution
"""
import glob
import os
import cv2
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
LABEL_DIR = PROJECT_ROOT / "data" / "annotations" / "detection" / "yolo_format"
IMG_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"

def inspect():
    print("=" * 60)
    print("  YOLO ANNOTATIONS INSPECTION")
    print("=" * 60)
    
    label_files = glob.glob(str(LABEL_DIR / "*.txt"))
    image_files = glob.glob(str(IMG_DIR / "*.jpg"))
    
    print(f"Total image files in frontal extract: {len(image_files)}")
    print(f"Total label files in yolo_format: {len(label_files)}")
    
    class_counts = {}
    obj_count = 0
    dimensions = set()
    bbox_coords = []
    
    for lf in label_files:
        stem = Path(lf).stem
        img_file = IMG_DIR / f"{stem}.jpg"
        if not img_file.exists():
            print(f"Warning: Label file {lf} has no matching image!")
            continue
            
        img = cv2.imread(str(img_file))
        if img is not None:
            dimensions.add(img.shape[:2])
            
        with open(lf, "r") as f:
            lines = f.read().strip().split("\n")
            
        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
            
            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
            obj_count += 1
            bbox_coords.append((cls_id, cx, cy, w, h))
            
    print("\nAnnotation Stats:")
    print(f"  - Number of annotated objects: {obj_count}")
    print(f"  - Class distribution: {class_counts}")
    print(f"  - Image dimensions found: {dimensions}")
    if len(bbox_coords) > 0:
        print(f"  - Example bbox coordinates (cls, cx, cy, w, h):")
        for coords in bbox_coords[:5]:
            print(f"    {coords}")
            
    # Check match list
    unlabelled_count = 0
    for im in image_files:
        stem = Path(im).stem
        lf = LABEL_DIR / f"{stem}.txt"
        if not lf.exists() or os.path.getsize(lf) == 0:
            unlabelled_count += 1
            
    print(f"  - Number of unlabelled (background) images: {unlabelled_count} out of {len(image_files)}")

if __name__ == "__main__":
    inspect()
