"""
Inference script for User-Collected Intraoral Images
Runs YOLO11, U-Net++, SegFormer, Mask2Former, and Boundary-Aware Fusion,
generating 2x3 qualitative comparison grids for all 7 images.
"""
import os
import sys
import json
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor, SegformerForSemanticSegmentation
import segmentation_models_pytorch as smp
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.preprocess import preprocess_intraoral_image

# Checkpoints
YOLO_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "yolo11" / "best.pt"
UNET_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "unetplusplus" / "best_model.pth"
SEGFORMER_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "segformer" / "best_model.pth"
MASK2FORMER_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "mask2former" / "best_model.pth"

# Directories
USER_IMG_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "user_collected" / "frontal"
VIS_DIR = PROJECT_ROOT / "visualization" / "user_collected_inference"
VIS_DIR.mkdir(parents=True, exist_ok=True)


def get_bbox_from_binary_mask(mask):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_idx = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        stat = stats[largest_idx]
        return (
            float(stat[cv2.CC_STAT_LEFT]),
            float(stat[cv2.CC_STAT_TOP]),
            float(stat[cv2.CC_STAT_LEFT] + stat[cv2.CC_STAT_WIDTH]),
            float(stat[cv2.CC_STAT_TOP] + stat[cv2.CC_STAT_HEIGHT])
        )
    return (0.0, 0.0, 0.0, 0.0)


def split_mask_to_left_right(combined_mask):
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
    print(f"Loading segmenter models on device: {device}...")
    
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
    
    # 3. Load Mask2Former
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-instance"
    )
    m2f.load_state_dict(torch.load(MASK2FORMER_CHECKPOINT, map_location=device))
    m2f.to(device)
    m2f.eval()
    
    processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-tiny-coco-instance")
    
    # 4. Load YOLO11
    print("Loading YOLO11 detector...")
    yolo = YOLO(str(YOLO_CHECKPOINT))
    
    return unet, segformer, m2f, processor, yolo, device


def run_inference():
    print("=" * 60)
    print("  RUNNING PIPELINE INFERENCE ON USER COLLECTED IMAGES")
    print("=" * 60)
    sys.stdout.flush()

    unet, segformer, m2f, processor, yolo, device = load_models()
    
    user_files = sorted(list(USER_IMG_DIR.glob("user_*.jpg")))
    
    for idx, path in enumerate(user_files):
        print(f"\nProcessing {path.name}...")
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [ERROR] Failed to load {path.name}")
            continue
            
        img_size = (256, 256)
        prep_img, metadata = preprocess_intraoral_image(
            img, target_size=img_size, apply_clahe=True, apply_denoise=True
        )
        x_tensor = torch.from_numpy(prep_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        
        # 1. Run YOLO11 (inference directly on preprocessed image)
        yolo_res = yolo(prep_img, imgsz=256, verbose=False)[0]
        panel_yolo = prep_img.copy()
        for box in yolo_res.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            cv2.rectangle(panel_yolo, (0, 0, 255), 2)  # Red box
            cv2.rectangle(panel_yolo, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(panel_yolo, f"{yolo.names[cls]} {conf:.2f}", (x1, max(0, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        # 2. Run U-Net++
        with torch.no_grad():
            unet_out = unet(x_tensor)
            unet_prob = torch.sigmoid(unet_out).squeeze().cpu().numpy()
            unet_mask = (unet_prob >= 0.5).astype(np.uint8) * 255
            unet_L, unet_R, unet_box_L, unet_box_R = split_mask_to_left_right(unet_mask)
            
        # 3. Run SegFormer
        with torch.no_grad():
            sf_out = segformer(x_tensor)
            logits_sf = sf_out.logits
            logits_sf_res = nn.functional.interpolate(logits_sf, size=img_size, mode="bilinear", align_corners=False)
            sf_prob = torch.sigmoid(logits_sf_res).squeeze().cpu().numpy()
            sf_mask = (sf_prob >= 0.5).astype(np.uint8) * 255
            sf_L, sf_R, sf_box_L, sf_box_R = split_mask_to_left_right(sf_mask)
            
        # 4. Run Mask2Former
        with torch.no_grad():
            m2f_out = m2f(pixel_values=x_tensor)
            result = processor.post_process_instance_segmentation(m2f_out, threshold=0.3, target_sizes=[img_size])[0]
            
        pred_masks = []
        for segment in result["segments_info"]:
            mask_id = segment["id"]
            binary_mask = (result["segmentation"] == mask_id).cpu().numpy().astype(np.uint8) * 255
            pred_masks.append(binary_mask)
            
        m2f_L = np.zeros(img_size, dtype=np.uint8)
        m2f_R = np.zeros(img_size, dtype=np.uint8)
        m2f_box_L = (0.0, 0.0, 0.0, 0.0)
        m2f_box_R = (0.0, 0.0, 0.0, 0.0)
        
        if len(pred_masks) >= 2:
            centroids = []
            for m in pred_masks:
                _, _, _, c = cv2.connectedComponentsWithStats(m)
                centroids.append(c[1][0] if len(c) > 1 else 0)
            sorted_indices = np.argsort(centroids)
            m2f_L = pred_masks[sorted_indices[0]]
            m2f_R = pred_masks[sorted_indices[1]]
            m2f_box_L = get_bbox_from_binary_mask(m2f_L)
            m2f_box_R = get_bbox_from_binary_mask(m2f_R)
        else:
            pred_comb_m2f = pred_masks[0] if len(pred_masks) == 1 else np.zeros(img_size, dtype=np.uint8)
            m2f_L, m2f_R, m2f_box_L, m2f_box_R = split_mask_to_left_right(pred_comb_m2f)

        m2f_prob = np.logical_or(m2f_L > 0, m2f_R > 0).astype(np.float32)

        # 5. Run Boundary-Aware Fusion
        dist_L = cv2.distanceTransform((m2f_L == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dist_R = cv2.distanceTransform((m2f_R == 0).astype(np.uint8), cv2.DIST_L2, 3)
        
        P_semantic = 0.5 * unet_prob + 0.5 * sf_prob
        mask_semantic = (P_semantic >= 0.5).astype(np.uint8) * 255
        
        fused_L = np.zeros(img_size, dtype=np.uint8)
        fused_R = np.zeros(img_size, dtype=np.uint8)
        
        foreground_pixels = (mask_semantic > 0)
        fused_L[foreground_pixels & (dist_L < dist_R)] = 255
        fused_R[foreground_pixels & (dist_L >= dist_R)] = 255

        # ----------------------------------------------------
        # Build 2x3 Qualitative Grid
        # ----------------------------------------------------
        # Grid layout:
        # Top-left: Original Image (prep_img)
        # Top-middle: YOLO11 detections (panel_yolo)
        # Top-right: U-Net++ prediction contours (Blue)
        # Bottom-left: SegFormer prediction contours (Red)
        # Bottom-middle: Mask2Former instances contours (Cyan)
        # Bottom-right: Boundary-Aware Fusion separate contours (Left=Green, Right=Yellow)
        
        # Row 1
        panel_orig = prep_img.copy()
        cv2.putText(panel_orig, "Original", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        panel_yolo_lbl = panel_yolo.copy()
        cv2.putText(panel_yolo_lbl, "YOLO11 Detections", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        panel_unet = prep_img.copy()
        cv2.drawContours(panel_unet, cv2.findContours(unet_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 0, 0), 2)
        cv2.putText(panel_unet, "U-Net++ Prediction", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Row 2
        panel_sf = prep_img.copy()
        cv2.drawContours(panel_sf, cv2.findContours(sf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 2)
        cv2.putText(panel_sf, "SegFormer Prediction", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        panel_m2f = prep_img.copy()
        cv2.drawContours(panel_m2f, cv2.findContours((m2f_prob*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 0), 2)
        cv2.putText(panel_m2f, "Mask2Former Instances", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        panel_fuse = prep_img.copy()
        cv2.drawContours(panel_fuse, cv2.findContours(fused_L, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 2)
        cv2.drawContours(panel_fuse, cv2.findContours(fused_R, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 2)
        cv2.putText(panel_fuse, "Boundary-Aware Fusion", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Assemble Grid
        row1 = np.hstack([panel_orig, panel_yolo_lbl, panel_unet])
        row2 = np.hstack([panel_sf, panel_m2f, panel_fuse])
        grid = np.vstack([row1, row2])
        
        # Save output
        out_path = VIS_DIR / f"{path.stem}_inference_grid.jpg"
        cv2.imwrite(str(out_path), grid)
        print(f"  Saved comparison grid: {out_path.relative_to(PROJECT_ROOT)}")
        
    print("\nInference and visualization generation complete!")

if __name__ == "__main__":
    run_inference()
