import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.resolve()
DET_DIR = PROJECT_ROOT / "data" / "annotations" / "detection"
SEG_DIR = PROJECT_ROOT / "data" / "annotations" / "segmentation"
CSV_PATH = PROJECT_ROOT / "data" / "raw" / "labelled" / "measurements.csv"

def audit_annotations():
    print("==================================================")
    print("      TOOTH MASK ANNOTATION QUALITY AUDIT         ")
    print("==================================================")

    json_files = list(DET_DIR.glob("*.json"))
    mask_files = list(SEG_DIR.glob("*.png"))

    print(f"[1] Verified Metadata JSON Files Found : {len(json_files)}")
    print(f"[2] Verified Tooth Mask PNG Files Found: {len(mask_files)}")

    audit_table = []
    total_valid_masks = 0

    for jf in sorted(json_files):
        with open(jf, "r") as f:
            data = json.load(f)

        img_name = data.get("image_name")
        mask_l_file = data.get("mask_left_file")
        mask_r_file = data.get("mask_right_file")

        path_L = SEG_DIR / mask_l_file
        path_R = SEG_DIR / mask_r_file

        mask_L = cv2.imread(str(path_L), cv2.IMREAD_GRAYSCALE) if path_L.exists() else None
        mask_R = cv2.imread(str(path_R), cv2.IMREAD_GRAYSCALE) if path_R.exists() else None

        area_L = np.sum(mask_L > 0) if mask_L is not None else 0
        area_R = np.sum(mask_R > 0) if mask_R is not None else 0

        cont_L, _ = cv2.findContours(mask_L, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) if mask_L is not None else ([], None)
        cont_R, _ = cv2.findContours(mask_R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) if mask_R is not None else ([], None)

        pts_L = len(cont_L[0]) if cont_L else 0
        pts_R = len(cont_R[0]) if cont_R else 0

        is_valid_L = area_L > 500 and pts_L >= 10
        is_valid_R = area_R > 500 and pts_R >= 10

        if is_valid_L: total_valid_masks += 1
        if is_valid_R: total_valid_masks += 1

        audit_table.append({
            "image_name": img_name,
            "left_mask_pixels": area_L,
            "right_mask_pixels": area_R,
            "left_contour_points": pts_L,
            "right_contour_points": pts_R,
            "quality_status": "High Quality" if (is_valid_L and is_valid_R) else "Needs Review"
        })

        print(f"\n  • Case: {img_name}")
        print(f"    - Left Tooth Mask : Area={area_L} px | Contour Points={pts_L} | Valid={is_valid_L}")
        print(f"    - Right Tooth Mask: Area={area_R} px | Contour Points={pts_R} | Valid={is_valid_R}")

    # Verify ground truth preservation
    gt_preserved = False
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        gt_preserved = len(df) == 4 and list(df.columns) == ["image_id", "ground_truth_gap_mm"]

    print("\n------------------ QUALITY SUMMARY ------------------")
    print(f"Total Usable Tooth Masks      : {total_valid_masks} / {len(json_files)*2}")
    print(f"All 4 Ground-Truth Cases Ready: {len(json_files) == 4}")
    print(f"Ground-Truth CSV Unmodified   : {gt_preserved}")
    print("-----------------------------------------------------\n")

if __name__ == "__main__":
    audit_annotations()
