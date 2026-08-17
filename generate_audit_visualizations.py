"""
Generates visual quality audit images for the 40 benchmarking images.
For each image, it creates a grid visualization showing:
1. Original image
2. Left mask
3. Right mask
4. Overlay of masks on image
5. Bounding boxes
6. Detected gap region (bounding box subtraction or boundary proximity)
Saves results to visualization/pseudo_label_audit/
"""
import os
import json
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/sanyu/OneDrive/Desktop/Automated diastema")
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
PSEUDO_LABEL_DIR = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels"
OUTPUT_DIR = PROJECT_ROOT / "visualization" / "pseudo_label_audit"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_visualizations():
    print("=" * 60)
    print("  GENERATING VISUAL AUDIT IMAGES FOR PSEUDO-LABELS")
    print("=" * 60)

    json_files = list(PSEUDO_LABEL_DIR.glob("*.json"))
    if not json_files:
        print("No pseudo-label files found.")
        return

    count = 0
    for jf in sorted(json_files):
        with open(jf, "r") as f:
            data = json.load(f)

        img_id = data["image_id"]
        img_name = data["image_name"]
        img_path = RAW_UNLABELLED_DIR / img_name

        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]

        # Load masks
        mask_l_file = data["mask_left_file"]
        mask_r_file = data["mask_right_file"]
        mask_L = cv2.imread(str(PSEUDO_LABEL_DIR / mask_l_file), cv2.IMREAD_GRAYSCALE)
        mask_R = cv2.imread(str(PSEUDO_LABEL_DIR / mask_r_file), cv2.IMREAD_GRAYSCALE)

        if mask_L is None or mask_R is None:
            continue

        # Downsample for grid display (max width 600 per sub-panel)
        grid_scale = 600.0 / w
        new_w, new_h = int(w * grid_scale), int(h * grid_scale)

        img_disp = cv2.resize(img, (new_w, new_h))
        mask_L_disp = cv2.resize(mask_L, (new_w, new_h))
        mask_R_disp = cv2.resize(mask_R, (new_w, new_h))

        # 1. Original Image (RGB)
        panel_orig = img_disp.copy()

        # 2. Left Mask (binary)
        panel_mask_L = cv2.cvtColor(mask_L_disp, cv2.COLOR_GRAY2BGR)

        # 3. Right Mask (binary)
        panel_mask_R = cv2.cvtColor(mask_R_disp, cv2.COLOR_GRAY2BGR)

        # 4. Overlay of both masks (green = left, blue = right)
        panel_overlay = img_disp.copy()
        overlay_mask = np.zeros_like(img_disp)
        overlay_mask[mask_L_disp > 0] = [0, 255, 0]  # Green
        overlay_mask[mask_R_disp > 0] = [255, 0, 0]  # Blue
        cv2.addWeighted(overlay_mask, 0.4, panel_overlay, 0.6, 0, panel_overlay)

        # 5. Bounding boxes drawn on image
        panel_boxes = img_disp.copy()
        box_left = data["box_left"]
        box_right = data["box_right"]

        bl_scaled = [int(x * grid_scale) for x in box_left]
        br_scaled = [int(x * grid_scale) for x in box_right]

        cv2.rectangle(panel_boxes, (bl_scaled[0], bl_scaled[1]), (bl_scaled[2], bl_scaled[3]), (0, 255, 0), 2)
        cv2.rectangle(panel_boxes, (br_scaled[0], br_scaled[1]), (br_scaled[2], br_scaled[3]), (255, 0, 0), 2)

        # 6. Detected gap region (draw red line between central incisors)
        panel_gap = img_disp.copy()
        # Draw a line from the right edge of left box to left edge of right box
        gap_x1 = bl_scaled[2]
        gap_x2 = br_scaled[0]
        gap_y = (bl_scaled[1] + bl_scaled[3]) // 2
        cv2.line(panel_gap, (gap_x1, gap_y), (gap_x2, gap_y), (0, 0, 255), 3)
        cv2.putText(panel_gap, f"Gap: {gap_x2 - gap_x1} px", (gap_x1, gap_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Assemble 2x3 Grid
        row1 = np.hstack([panel_orig, panel_mask_L, panel_mask_R])
        row2 = np.hstack([panel_overlay, panel_boxes, panel_gap])
        grid = np.vstack([row1, row2])

        # Write labels on grid panels
        cv2.putText(grid, "1. Original Image", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(grid, "2. Left Tooth Mask", (new_w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(grid, "3. Right Tooth Mask", (new_w * 2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(grid, "4. Fused Overlay", (10, new_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(grid, "5. Bounding Box Prompts", (new_w + 10, new_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(grid, "6. Detected Gap Region", (new_w * 2 + 10, new_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        dest_path = OUTPUT_DIR / f"{img_id}_audit_grid.jpg"
        cv2.imwrite(str(dest_path), grid)

        count += 1
        print(f"  [{count:02d}] Grid saved: {dest_path.name}")

    print("=" * 60)
    print(f"Completed! Generated visual quality grid for {count} images.")
    print("=" * 60)


if __name__ == "__main__":
    generate_visualizations()
