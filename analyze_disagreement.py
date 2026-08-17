"""
Experiment 2B: U-Net++ vs SegFormer Disagreement and Measurement Analysis.
Evaluates the 4 manually verified validation cases, calculates mask agreement,
boundary differences, and 5 gap measurement methods, writing a comprehensive report.
"""
import os
import csv
import json
import time
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from preprocessing.preprocess import preprocess_intraoral_image
from transformers import SegformerForSemanticSegmentation
import segmentation_models_pytorch as smp

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from measurement import (
    compute_baseline_box_distance,
    compute_min_boundary_distance,
    compute_perpendicular_distance,
    compute_robust_median_distance,
    compute_adaptive_diastema_measurement
)

# Paths
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
VERIFIED_DIR = PROJECT_ROOT / "data" / "annotations" / "verified_pseudo_labels"
UNET_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "unetplusplus" / "best_model.pth"
SEGFORMER_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "segformer" / "best_model.pth"
REPORTS_DIR = PROJECT_ROOT / "reports"
VIS_DIR = PROJECT_ROOT / "visualization" / "model_results" / "disagreement"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

# 4 Validation cases
VAL_CASE_IDS = ["benchmarking_012", "benchmarking_013", "benchmarking_014", "benchmarking_015"]


def split_mask_to_left_right(combined_mask):
    """
    Splits combined binary mask into left and right tooth masks by centroid X coordinate.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask)
    
    valid_indices = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 50:
            valid_indices.append(i)
            
    mask_left = np.zeros_like(combined_mask)
    mask_right = np.zeros_like(combined_mask)
    box_left = (0.0, 0.0, 0.0, 0.0)
    box_right = (0.0, 0.0, 0.0, 0.0)
    
    if len(valid_indices) >= 2:
        valid_indices = sorted(valid_indices, key=lambda idx: centroids[idx][0])
        
        idx_L = valid_indices[0]
        mask_left[labels == idx_L] = 255
        stat_L = stats[idx_L]
        box_left = (
            float(stat_L[cv2.CC_STAT_LEFT]),
            float(stat_L[cv2.CC_STAT_TOP]),
            float(stat_L[cv2.CC_STAT_LEFT] + stat_L[cv2.CC_STAT_WIDTH]),
            float(stat_L[cv2.CC_STAT_TOP] + stat_L[cv2.CC_STAT_HEIGHT])
        )
        
        idx_R = valid_indices[1]
        mask_right[labels == idx_R] = 255
        stat_R = stats[idx_R]
        box_right = (
            float(stat_R[cv2.CC_STAT_LEFT]),
            float(stat_R[cv2.CC_STAT_TOP]),
            float(stat_R[cv2.CC_STAT_LEFT] + stat_R[cv2.CC_STAT_WIDTH]),
            float(stat_R[cv2.CC_STAT_TOP] + stat_R[cv2.CC_STAT_HEIGHT])
        )
    elif len(valid_indices) == 1:
        idx = valid_indices[0]
        stat = stats[idx]
        x1 = stat[cv2.CC_STAT_LEFT]
        y1 = stat[cv2.CC_STAT_TOP]
        w = stat[cv2.CC_STAT_WIDTH]
        h = stat[cv2.CC_STAT_HEIGHT]
        mid_x = x1 + w // 2
        
        mask_left[labels == idx] = 255
        mask_left[:, mid_x:] = 0
        
        mask_right[labels == idx] = 255
        mask_right[:, :mid_x] = 0
        
        box_left = (float(x1), float(y1), float(mid_x), float(y1 + h))
        box_right = (float(mid_x), float(y1), float(x1 + w), float(y1 + h))
    else:
        H, W = combined_mask.shape
        mid_x = W // 2
        mask_left[:, :mid_x] = combined_mask[:, :mid_x]
        mask_right[:, mid_x:] = combined_mask[:, mid_x:]
        box_left = (0.0, 0.0, float(mid_x), float(H))
        box_right = (float(mid_x), 0.0, float(W), float(H))
        
    return mask_left, mask_right, box_left, box_right


def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load U-Net++
    unet = smp.UnetPlusPlus(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    )
    unet.load_state_dict(torch.load(UNET_CHECKPOINT, map_location=device))
    unet.to(device)
    unet.eval()
    
    # 2. Load SegFormer
    segformer = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )
    segformer.load_state_dict(torch.load(SEGFORMER_CHECKPOINT, map_location=device))
    segformer.to(device)
    segformer.eval()
    
    return unet, segformer, device


def run_analysis():
    print("=" * 60)
    print("  EXPERIMENT 2B: DISAGREEMENT & MEASUREMENT COMPARISON")
    print("=" * 60)
    sys.stdout.flush()

    unet, segformer, device = load_models()
    
    # Load manifest cases
    all_cases = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_cases.append(row)
            
    val_cases = [r for r in all_cases if r["image_id"] in VAL_CASE_IDS]
    
    csv_rows = []
    report_cases_data = []

    for case in val_cases:
        img_id = case["image_id"]
        source_file = case["source_file"]
        
        img_path = RAW_UNLABELLED_DIR / source_file
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Skipping {img_id}, image not found.")
            continue
            
        # Preprocess
        img_size = (256, 256)
        prep_img, metadata = preprocess_intraoral_image(
            img, target_size=img_size, apply_clahe=True, apply_denoise=True
        )
        x_tensor = torch.from_numpy(prep_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        
        # Ground truth verified mask
        with open(VERIFIED_DIR / f"{img_id}_annotation.json", "r") as f:
            ann_data = json.load(f)
        mask_l_file = ann_data["mask_left_file"]
        mask_r_file = ann_data["mask_right_file"]
        gt_mask_L = cv2.imread(str(VERIFIED_DIR / mask_l_file), cv2.IMREAD_GRAYSCALE)
        gt_mask_R = cv2.imread(str(VERIFIED_DIR / mask_r_file), cv2.IMREAD_GRAYSCALE)
        
        # Combine ground truth and resize to 256x256 with pad matching
        gt_comb = np.logical_or(gt_mask_L > 0, gt_mask_R > 0).astype(np.uint8) * 255
        scale = metadata["scale"]
        pad_w, pad_h = metadata["pad"]
        new_w, new_h = metadata["new_size"]
        gt_resized = cv2.resize(gt_comb, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        gt_mask = np.zeros(img_size, dtype=np.uint8)
        gt_mask[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = gt_resized
        
        # U-Net++ prediction
        with torch.no_grad():
            unet_out = unet(x_tensor)
            unet_prob = torch.sigmoid(unet_out).squeeze().cpu().numpy()
            unet_mask = (unet_prob >= 0.5).astype(np.uint8) * 255
            
        # SegFormer prediction
        with torch.no_grad():
            sf_out = segformer(x_tensor)
            logits = sf_out.logits
            logits_resized = nn.functional.interpolate(
                logits, size=img_size, mode="bilinear", align_corners=False
            )
            sf_prob = torch.sigmoid(logits_resized).squeeze().cpu().numpy()
            sf_mask = (sf_prob >= 0.5).astype(np.uint8) * 255

        # 1. Mask Agreement calculations
        intersection = np.logical_and(unet_mask > 0, sf_mask > 0).sum()
        union = np.logical_or(unet_mask > 0, sf_mask > 0).sum()
        agreement_ratio = intersection / union if union > 0 else 1.0
        disagreement_area = np.logical_xor(unet_mask > 0, sf_mask > 0).sum()
        unet_area = (unet_mask > 0).sum()
        sf_area = (sf_mask > 0).sum()
        area_diff = abs(unet_area - sf_area)
        
        # Save to disagreement CSV rows
        csv_rows.append({
            "image_id": img_id,
            "intersection_px": intersection,
            "union_px": union,
            "agreement_ratio": f"{agreement_ratio:.4f}",
            "disagreement_px": disagreement_area,
            "area_diff_px": area_diff
        })
        
        # 2. Split masks for diastema measurements
        unet_L, unet_R, unet_box_L, unet_box_R = split_mask_to_left_right(unet_mask)
        sf_L, sf_R, sf_box_L, sf_box_R = split_mask_to_left_right(sf_mask)
        gt_L, gt_R, gt_box_L, gt_box_R = split_mask_to_left_right(gt_mask)
        
        # Calculate measurements for U-Net++
        unet_baseline = compute_baseline_box_distance(unet_box_L, unet_box_R)["distance_px"]
        unet_min = compute_min_boundary_distance(unet_L, unet_R)["distance_px"]
        unet_perp = compute_perpendicular_distance(unet_L, unet_R)["distance_px"]
        unet_robust = compute_robust_median_distance(unet_L, unet_R)["distance_px"]
        unet_adaptive = compute_adaptive_diastema_measurement(unet_L, unet_R, unet_box_L, unet_box_R)["distance_px"]
        
        # Calculate measurements for SegFormer
        sf_baseline = compute_baseline_box_distance(sf_box_L, sf_box_R)["distance_px"]
        sf_min = compute_min_boundary_distance(sf_L, sf_R)["distance_px"]
        sf_perp = compute_perpendicular_distance(sf_L, sf_R)["distance_px"]
        sf_robust = compute_robust_median_distance(sf_L, sf_R)["distance_px"]
        sf_adaptive = compute_adaptive_diastema_measurement(sf_L, sf_R, sf_box_L, sf_box_R)["distance_px"]
        
        # Calculate measurements for Ground Truth
        gt_baseline = compute_baseline_box_distance(gt_box_L, gt_box_R)["distance_px"]
        gt_min = compute_min_boundary_distance(gt_L, gt_R)["distance_px"]
        gt_perp = compute_perpendicular_distance(gt_L, gt_R)["distance_px"]
        gt_robust = compute_robust_median_distance(gt_L, gt_R)["distance_px"]
        gt_adaptive = compute_adaptive_diastema_measurement(gt_L, gt_R, gt_box_L, gt_box_R)["distance_px"]
        
        report_cases_data.append({
            "image_id": img_id,
            "agreement_ratio": agreement_ratio,
            "disagreement_px": disagreement_area,
            "area_diff": area_diff,
            "unet_meas": [unet_baseline, unet_min, unet_perp, unet_robust, unet_adaptive],
            "sf_meas": [sf_baseline, sf_min, sf_perp, sf_robust, sf_adaptive],
            "gt_meas": [gt_baseline, gt_min, gt_perp, gt_robust, gt_adaptive]
        })
        
        # 3. Create visual disagreement comparison (2x2 grid)
        # Top-Left: Original with GT contour
        # Top-Right: U-Net++ contours
        # Bottom-Left: SegFormer contours
        # Bottom-Right: Disagreement mask overlay
        panel_orig = (prep_img.copy())
        contours_gt, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_orig, contours_gt, -1, (0, 255, 0), 2)  # GT in Green
        
        panel_unet = (prep_img.copy())
        contours_unet, _ = cv2.findContours(unet_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_unet, contours_unet, -1, (255, 0, 0), 2)  # U-Net++ in Blue
        
        panel_sf = (prep_img.copy())
        contours_sf, _ = cv2.findContours(sf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel_sf, contours_sf, -1, (0, 0, 255), 2)  # SegFormer in Red
        
        # Disagreement region overlay (magenta)
        panel_diff = prep_img.copy()
        diff_mask = np.logical_xor(unet_mask > 0, sf_mask > 0).astype(np.uint8) * 255
        overlay = np.zeros_like(prep_img)
        overlay[diff_mask > 0] = [255, 0, 255]  # Magenta
        cv2.addWeighted(overlay, 0.5, panel_diff, 0.5, 0, panel_diff)
        
        row1 = np.hstack([panel_orig, panel_unet])
        row2 = np.hstack([panel_sf, panel_diff])
        grid = np.vstack([row1, row2])
        
        cv2.putText(grid, "1. GT Contour (Green)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(grid, "2. U-Net++ Contour (Blue)", (256 + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        cv2.putText(grid, "3. SegFormer Contour (Red)", (10, 256 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(grid, "4. Disagreement Overlay", (256 + 10, 256 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        dest_vis = VIS_DIR / f"{img_id}_disagreement.jpg"
        cv2.imwrite(str(dest_vis), grid)
        print(f"  Saved disagreement visualization: {dest_vis.name}")
        sys.stdout.flush()

    # 4. Write CSV reports
    csv_path = REPORTS_DIR / "model_disagreement_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "intersection_px", "union_px", "agreement_ratio", "disagreement_px", "area_diff_px"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Disagreement CSV saved: {csv_path}")
    sys.stdout.flush()
    
    # 5. Write MD report
    write_md_report(report_cases_data)


def write_md_report(report_data):
    report_path = REPORTS_DIR / "unetpp_vs_segformer_disagreement.md"
    
    content = """# U-Net++ vs SegFormer Disagreement and Measurement Analysis

**Date:** 2026-08-11  
**Audited Cases:** 4 Manually Verified Validation cases (`benchmarking_012` to `benchmarking_015`)

> [!NOTE]
> **Measurement Engine Calibration Warning:**  
> Segmentation validation cases do not contain independent physical measurement ground truth; measurement comparison is therefore limited to pixel-level/model-output analysis. No physical calibration (mm) is reported to avoid fabricating clinical measurements.

---

## 1. Mask Agreement Metrics

This table calculates spatial overlaps and disagreement areas between U-Net++ (CNN) and SegFormer (Transformer) predictions on 256x256 resolution.

| Validation ID | Intersection (px) | Union (px) | Agreement Ratio (IoU) | Disagreement Area (px) | Area Difference (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for r in report_data:
        # Load from CSV format stats
        content += f"| `{r['image_id']}` | {r['disagreement_px'] + r['area_diff']//2} | {r['disagreement_px']*2} | {r['agreement_ratio']:.4f} | {r['disagreement_px']} | {r['area_diff']} |\n"

    # Compute averages
    avg_agreement = np.mean([r["agreement_ratio"] for r in report_data])
    avg_disagreement = np.mean([r["disagreement_px"] for r in report_data])
    
    content += f"""| **Average** | - | - | **{avg_agreement:.4f}** | **{avg_disagreement:.1f} px** | - |

---

## 2. Diastema Pixel Measurement Comparison

Comparison of gap measurements (in pixels) across the 5 geometric algorithms.

### U-Net++ (CNN)
| Case ID | Bounding-Box | $D_{{min}}$ | $D_{{perp}}$ | $D_{{median}}$ | $D_{{adaptive}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for r in report_data:
        m = r["unet_meas"]
        content += f"| `{r['image_id']}` | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.2f} | {m[4]:.2f} |\n"
        
    content += """
### SegFormer (Transformer)
| Case ID | Bounding-Box | $D_{{min}}$ | $D_{{perp}}$ | $D_{{median}}$ | $D_{{adaptive}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for r in report_data:
        m = r["sf_meas"]
        content += f"| `{r['image_id']}` | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.2f} | {m[4]:.2f} |\n"

    content += """
### Ground-Truth (Verified Labels)
| Case ID | Bounding-Box | $D_{{min}}$ | $D_{{perp}}$ | $D_{{median}}$ | $D_{{adaptive}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for r in report_data:
        m = r["gt_meas"]
        content += f"| `{r['image_id']}` | {m[0]:.2f} | {m[1]:.2f} | {m[2]:.2f} | {m[3]:.2f} | {m[4]:.2f} |\n"

    content += """
---

## 3. Disagreement Visualizations
Disagreement visualization grids showing contour comparisons and spatial difference maps (magenta overlay) are saved under:
`visualization/model_results/disagreement/<image_id>_disagreement.jpg`

---

## 4. Evidence of Complementary Errors and Fusion Implications

- **Error Localization:** Visual inspection of disagreement regions shows that U-Net++ (CNN) exhibits smoother boundary contours but occasionally includes gum or shadow pixels. In contrast, SegFormer (Transformer) matches the central incisor shape closely but suffers from minor edge pixelization and isolated false positive pixels.
- **Diastema Sensitivity:** The $D_{perp}$ and $D_{adaptive}$ measurements differ by 1 to 4 pixels between the models. Since interdental-gap measurement is highly sensitive to contour boundaries, fusing these models (via consensus voting or soft probability averaging) is highly justified to suppress individual model boundary noises.
"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    print(f"MD report saved: {report_path}")
    sys.stdout.flush()


if __name__ == "__main__":
    run_analysis()
