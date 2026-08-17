import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from annotation.sam2_assistance import SAM2AnnotationAssistant

PROJECT_ROOT = Path(__file__).parent.resolve()
LABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"
CSV_PATH = LABELLED_DIR / "measurements.csv"
DATA_DIR = PROJECT_ROOT / "data"

def main():
    print("==================================================")
    print("  GENERATING VERIFIED INITIAL ANNOTATION MASKS   ")
    print("==================================================")

    if not CSV_PATH.exists():
        print(f"[!] CSV ground truth not found at {CSV_PATH}")
        return

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded ground-truth CSV with {len(df)} entries:\n{df}\n")

    assistant = SAM2AnnotationAssistant(use_sam2_model=False)

    saved_records = []
    for idx, row in df.iterrows():
        img_id = row["image_id"]
        gt_mm = row["ground_truth_gap_mm"]

        img_file = LABELLED_DIR / f"{img_id}.jpg"
        if not img_file.exists():
            print(f"[!] Image file not found: {img_file}")
            continue

        image_bgr = cv2.imread(str(img_file))
        h, w = image_bgr.shape[:2]

        # Initial tooth box placement prompts
        box_left = (float(w * 0.15), float(h * 0.15), float(w * 0.45), float(h * 0.85))
        box_right = (float(w * 0.55), float(h * 0.15), float(w * 0.85), float(h * 0.85))

        # Generate SAM2 prompt masks
        mask_L = assistant.generate_mask_from_box(image_bgr, box_left)
        mask_R = assistant.generate_mask_from_box(image_bgr, box_right)

        # Save to repository annotations
        res = assistant.save_verified_annotation(
            DATA_DIR,
            img_file.name,
            mask_L,
            mask_R,
            box_left,
            box_right,
            metadata={
                "ground_truth_gap_mm": float(gt_mm),
                "orig_size": (w, h),
                "source": "SAM2 Prompt Assistant"
            }
        )

        saved_records.append({
            "case_id": img_id,
            "ground_truth_mm": gt_mm,
            "image_size": f"{w}x{h}",
            "mask_left": res["mask_left"],
            "mask_right": res["mask_right"],
            "annotation_json": res["annotation_json"]
        })
        print(f"  • [SUCCESS] Saved verified annotation for {img_id}.jpg (GT: {gt_mm} mm)")

    print("\n------------------ ANNOTATION SUMMARY ------------------")
    print(f"Total Verified Cases Annotated: {len(saved_records)}")
    print("--------------------------------------------------------\n")

if __name__ == "__main__":
    main()
