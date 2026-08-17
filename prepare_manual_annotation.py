"""
Prepare Manual Annotation Proposals
Runs multi-model inference to obtain central incisor bounding box prompts,
runs SAM2AnnotationAssistant (GrabCut fallback) on high-resolution source images,
and saves the draft masks and metadata to data/annotations/user_collected_drafts/.
"""
import os
import sys
import json
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor, SegformerForSemanticSegmentation
import segmentation_models_pytorch as smp

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.preprocess import preprocess_intraoral_image
from run_user_inference import split_mask_to_left_right, get_bbox_from_binary_mask
from annotation.sam2_assistance import SAM2AnnotationAssistant

# Checkpoints
UNET_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "unetplusplus" / "best_model.pth"
SEGFORMER_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "segformer" / "best_model.pth"
MASK2FORMER_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "mask2former" / "best_model.pth"

# Directories
USER_IMG_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "user_collected" / "frontal"
DRAFT_OUT_DIR = PROJECT_ROOT / "data" / "annotations" / "user_collected_drafts"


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
    unet.to(device).eval()
    
    # 2. Load SegFormer
    segformer = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )
    segformer.load_state_dict(torch.load(SEGFORMER_CHECKPOINT, map_location=device))
    segformer.to(device).eval()
    
    # 3. Load Mask2Former
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-instance"
    )
    m2f.load_state_dict(torch.load(MASK2FORMER_CHECKPOINT, map_location=device))
    m2f.to(device).eval()
    
    processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-tiny-coco-instance")
    
    return unet, segformer, m2f, processor, device


def prepare_drafts():
    print("=" * 60)
    print("  PREPARING MANUAL ANNOTATION DRAFTS FOR CLASS A CANDIDATES")
    print("=" * 60)
    
    unet, segformer, m2f, processor, device = load_models()
    assistant = SAM2AnnotationAssistant(use_sam2_model=False)  # Bootstrapping helper
    
    # Class A files
    class_a_files = ["user_004.jpg", "user_007.jpg"]
    
    DRAFT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    for filename in class_a_files:
        path = USER_IMG_DIR / filename
        print(f"\nProcessing draft for {filename}...")
        img = cv2.imread(str(path))
        if img is None:
            print(f"  [ERROR] Failed to load {filename}")
            continue
            
        orig_h, orig_w = img.shape[:2]
        img_size = (256, 256)
        prep_img, metadata = preprocess_intraoral_image(
            img, target_size=img_size, apply_clahe=True, apply_denoise=True
        )
        x_tensor = torch.from_numpy(prep_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        
        # 1. Run U-Net++
        with torch.no_grad():
            unet_out = unet(x_tensor)
            unet_prob = torch.sigmoid(unet_out).squeeze().cpu().numpy()
            
        # 2. Run SegFormer
        with torch.no_grad():
            sf_out = segformer(x_tensor)
            logits_sf = sf_out.logits
            logits_sf_res = nn.functional.interpolate(logits_sf, size=img_size, mode="bilinear", align_corners=False)
            sf_prob = torch.sigmoid(logits_sf_res).squeeze().cpu().numpy()
            
        # 3. Run Mask2Former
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
        
        if len(pred_masks) >= 2:
            centroids = []
            for m in pred_masks:
                _, _, _, c = cv2.connectedComponentsWithStats(m)
                centroids.append(c[1][0] if len(c) > 1 else 0)
            sorted_indices = np.argsort(centroids)
            m2f_L = pred_masks[sorted_indices[0]]
            m2f_R = pred_masks[sorted_indices[1]]
        else:
            pred_comb_m2f = pred_masks[0] if len(pred_masks) == 1 else np.zeros(img_size, dtype=np.uint8)
            m2f_L, m2f_R, _, _ = split_mask_to_left_right(pred_comb_m2f)

        # 4. Boundary-Aware Fusion split
        dist_L = cv2.distanceTransform((m2f_L == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dist_R = cv2.distanceTransform((m2f_R == 0).astype(np.uint8), cv2.DIST_L2, 3)
        
        P_semantic = 0.5 * unet_prob + 0.5 * sf_prob
        mask_semantic = (P_semantic >= 0.5).astype(np.uint8) * 255
        
        fused_L = np.zeros(img_size, dtype=np.uint8)
        fused_R = np.zeros(img_size, dtype=np.uint8)
        
        foreground_pixels = (mask_semantic > 0)
        fused_L[foreground_pixels & (dist_L < dist_R)] = 255
        fused_R[foreground_pixels & (dist_L >= dist_R)] = 255
        
        fused_box_L = get_bbox_from_binary_mask(fused_L)
        fused_box_R = get_bbox_from_binary_mask(fused_R)
        
        # 5. Map Bounding Boxes back to original resolution
        pad_w, pad_h = metadata["pad"]
        new_w, new_h = metadata["new_size"]
        scale_x = orig_w / new_w
        scale_y = orig_h / new_h
        
        def map_box(box):
            x1, y1, x2, y2 = box
            # Remove padding padding
            x1 = max(0.0, x1 - pad_w)
            y1 = max(0.0, y1 - pad_h)
            x2 = max(0.0, x2 - pad_w)
            y2 = max(0.0, y2 - pad_h)
            # Scale
            return (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
            
        orig_box_L = map_box(fused_box_L)
        orig_box_R = map_box(fused_box_R)
        
        print(f"  - Proposing Left Box  : {list(map(int, orig_box_L))}")
        print(f"  - Proposing Right Box : {list(map(int, orig_box_R))}")
        
        # 6. Run SAM2 Assistant (GrabCut) on original image using the box prompts
        mask_L_high = assistant.generate_mask_from_box(img, orig_box_L)
        mask_R_high = assistant.generate_mask_from_box(img, orig_box_R)
        
        # 7. Save drafts
        paths = assistant.save_verified_annotation(
            output_dir=DRAFT_OUT_DIR,
            image_name=filename,
            mask_left=mask_L_high,
            mask_right=mask_R_high,
            box_left=orig_box_L,
            box_right=orig_box_R,
            metadata={
                "source": "USER_COLLECTED",
                "original_dimensions": [orig_w, orig_h],
                "diastema_mm": None,
                "notes": "Pre-annotation proposal initialized from multi-model fusion split and GrabCut edge refinement."
            }
        )
        
        print(f"  - Draft masks saved to   : {Path(paths['mask_left']).relative_to(PROJECT_ROOT)}")
        print(f"  - Draft annotation saved : {Path(paths['annotation_json']).relative_to(PROJECT_ROOT)}")

    print("\nAnnotation draft proposals preparation complete!")

if __name__ == "__main__":
    prepare_drafts()
