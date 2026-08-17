"""
Create User Collected Dataset Manifest
Relocates and audits the 7 user-collected images, saving their statistics to a manifest CSV.
"""
import os
import csv
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
USER_IMG_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "user_collected" / "frontal"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
MANIFEST_PATH = METADATA_DIR / "user_collected_manifest.csv"

def create_manifest():
    print("=" * 60)
    print("  CREATING USER-COLLECTED DATASET MANIFEST")
    print("=" * 60)
    
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    user_files = sorted(list(USER_IMG_DIR.glob("user_*.jpg")))
    
    if not user_files:
        print(f"Error: No user images found in {USER_IMG_DIR}")
        return
        
    manifest_rows = []
    
    for idx, path in enumerate(user_files):
        img_id = f"user_collected_{idx+1:03d}"
        filename = path.name
        
        # Load and compute stats
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [Warning] Failed to load {filename}")
            continue
            
        h, w, c = img.shape
        aspect = w / h
        
        # Grayscale version for brightness/contrast/sharpness
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        row = {
            "image_id": img_id,
            "filename": filename,
            "source": "USER_COLLECTED",
            "view": "FRONTAL",
            "width": w,
            "height": h,
            "aspect_ratio": f"{aspect:.4f}",
            "brightness": f"{brightness:.4f}",
            "sharpness": f"{sharpness:.4f}",
            "annotation_status": "UNLABELLED",
            "segmentation_status": "NOT_ANNOTATED",
            "detection_status": "NOT_ANNOTATED",
            "training_status": "NOT_INCLUDED"
        }
        manifest_rows.append(row)
        print(f"Audited {filename}: Size={w}x{h}, Sharpness={sharpness:.2f}, Brightness={brightness:.2f}")

    # Write CSV manifest
    fieldnames = [
        "image_id", "filename", "source", "view", "width", "height",
        "aspect_ratio", "brightness", "sharpness", "annotation_status",
        "segmentation_status", "detection_status", "training_status"
    ]
    
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)
        
    print(f"\nManifest successfully written: {MANIFEST_PATH} ({len(manifest_rows)} rows)")

if __name__ == "__main__":
    create_manifest()
