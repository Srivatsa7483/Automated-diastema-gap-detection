"""
SegFormer Controlled Training and Evaluation Script.
Trains a SegFormer (nvidia/segformer-b0-finetuned-ade-512-512) model on tooth segmentation.
Reserves the 4 original ground-truth cases as a protected evaluation set.
"""
import os
import csv
import json
import time
import sys
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from preprocessing.preprocess import preprocess_intraoral_image
from evaluation.metrics import compute_segmentation_metrics
from transformers import SegformerForSemanticSegmentation

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
RAW_LABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
PSEUDO_DIR = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels"
VERIFIED_DIR = PROJECT_ROOT / "data" / "annotations" / "verified_pseudo_labels"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "segformer"
VIS_DIR = PROJECT_ROOT / "visualization" / "model_results" / "segformer"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)


class ToothSegmentationDataset(Dataset):
    def __init__(self, cases, img_size=(256, 256), is_training=True):
        self.cases = cases
        self.img_size = img_size
        self.is_training = is_training

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]
        img_id = case["image_id"]
        source_ds = case["source_dataset"]
        source_file = case["source_file"]
        label_status = case["label_status"]

        # Read image
        if source_ds == "project_ground_truth":
            img_path = RAW_LABELLED_DIR / source_file
        else:
            img_path = RAW_UNLABELLED_DIR / source_file

        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")

        # Preprocess image using target resolution (aspect-ratio scale + padding)
        preprocessed_img, metadata = preprocess_intraoral_image(
            img, target_size=self.img_size, apply_clahe=True, apply_denoise=True
        )

        # Locate and load masks using JSON annotations to find actual filenames
        mask_folder = VERIFIED_DIR if label_status == "MANUALLY_VERIFIED" else PSEUDO_DIR
        json_file = mask_folder / f"{img_id}_annotation.json"
        
        with open(json_file, "r") as f:
            ann_data = json.load(f)
            
        mask_l_file = ann_data["mask_left_file"]
        mask_r_file = ann_data["mask_right_file"]

        mask_l_path = mask_folder / mask_l_file
        mask_r_path = mask_folder / mask_r_file

        mask_L = cv2.imread(str(mask_l_path), cv2.IMREAD_GRAYSCALE)
        mask_R = cv2.imread(str(mask_r_path), cv2.IMREAD_GRAYSCALE)

        if mask_L is None or mask_R is None:
            raise ValueError(f"Failed to load masks for {img_id} at {mask_folder}")

        # Combine masks
        combined_mask = np.logical_or(mask_L > 0, mask_R > 0).astype(np.uint8) * 255

        # Resize mask to same padded scale using metadata pad/scale values
        scale = metadata["scale"]
        pad_w, pad_h = metadata["pad"]
        new_w, new_h = metadata["new_size"]

        resized_mask = cv2.resize(combined_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        # Match padding of preprocessed_img
        padded_mask = np.zeros(self.img_size, dtype=np.uint8)
        padded_mask[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized_mask

        # Normalize outputs for PyTorch (HWC -> CHW, 0-1 range)
        x_tensor = torch.from_numpy(preprocessed_img.transpose(2, 0, 1)).float() / 255.0
        y_tensor = torch.from_numpy(padded_mask).float().unsqueeze(0) / 255.0

        return x_tensor, y_tensor, img_id


def dice_bce_loss(pred, target):
    bce = nn.functional.binary_cross_entropy_with_logits(pred, target)
    pred_sig = torch.sigmoid(pred)
    smooth = 1e-8
    intersection = (pred_sig * target).sum()
    union = pred_sig.sum() + target.sum()
    dice = 1.0 - (2.0 * intersection + smooth) / (union + smooth)
    return bce + dice


def train():
    print("=" * 60)
    print("  SEGFORMER SEGMENTATION MODEL TRAINING")
    print("=" * 60)
    sys.stdout.flush()

    # 1. Load manifest and split cases
    all_cases = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_cases.append(row)

    # conceptual subsets
    gt_cases = [r for r in all_cases if r["label_status"] == "GROUND_TRUTH"]
    verified_cases = [r for r in all_cases if r["label_status"] == "MANUALLY_VERIFIED"]
    auto_good = [r for r in all_cases if r["label_status"] == "AUTO_GOOD"]
    auto_acceptable = [r for r in all_cases if r["label_status"] == "AUTO_ACCEPTABLE"]

    print(f"Total manifest cases loaded: {len(all_cases)}")
    print(f"  - GROUND_TRUTH (Protected)  : {len(gt_cases)}")
    print(f"  - MANUALLY_VERIFIED         : {len(verified_cases)}")
    sys.stdout.flush()

    # Split:
    # Training set: 8 verified cases + all AUTO_GOOD + AUTO_ACCEPTABLE
    # Validation set: 4 verified cases
    train_cases = verified_cases[:8] + auto_good + auto_acceptable
    val_cases = verified_cases[8:]

    print(f"\nDataset Split:")
    print(f"  - Training Set   : {len(train_cases)} cases")
    print(f"  - Validation Set : {len(val_cases)} cases")
    sys.stdout.flush()

    img_size = (256, 256)
    train_ds = ToothSegmentationDataset(train_cases, img_size=img_size, is_training=True)
    val_ds = ToothSegmentationDataset(val_cases, img_size=img_size, is_training=False)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

    # 2. Build SegFormer model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining Device: {device}")
    sys.stdout.flush()

    # Load b0 (lightweight transformer)
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )
    model.to(device)

    # Use AdamW as optimizer (recommended for transformers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # 3. Training Loop
    epochs = 15
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}
    start_time = time.time()

    print("\nStarting Training Epochs...")
    sys.stdout.flush()
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        batch_idx = 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            # SegFormer expects output keys: logits
            outputs = model(x)
            logits = outputs.logits
            
            # SegFormer output is usually smaller resolution than input (1/4 scale: 64x64).
            # We must bilinear interpolate logits back to the input resolution (256x256).
            logits_resized = nn.functional.interpolate(
                logits, size=img_size, mode="bilinear", align_corners=False
            )
            
            loss = dice_bce_loss(logits_resized, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
            
            batch_idx += 1
            print(f"  Epoch {epoch:02d} | Batch {batch_idx}/{len(train_loader)} | Batch Loss: {loss.item():.4f}")
            sys.stdout.flush()

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                logits = outputs.logits
                logits_resized = nn.functional.interpolate(
                    logits, size=img_size, mode="bilinear", align_corners=False
                )
                loss = dice_bce_loss(logits_resized, y)
                val_loss += loss.item() * x.size(0)

        val_loss /= len(val_loader.dataset)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"  Epoch {epoch:02d}/{epochs:02d} Summary | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print("-" * 50)
        sys.stdout.flush()

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save Hugging Face pretrained config and PyTorch state dict
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pth")

    train_duration = time.time() - start_time
    print(f"\nTraining completed successfully in {train_duration:.2f} seconds!")
    sys.stdout.flush()

    # 4. Evaluate on Validation Set
    print("\nEvaluating SegFormer Model on Validation Set...")
    sys.stdout.flush()
    
    model.load_state_dict(torch.load(CHECKPOINT_DIR / "best_model.pth"))
    model.eval()

    val_metrics = []
    inference_times = []

    with torch.no_grad():
        for x, y, img_ids in val_loader:
            for idx in range(x.size(0)):
                x_single = x[idx].unsqueeze(0).to(device)
                y_single = y[idx].squeeze().cpu().numpy()

                t0 = time.time()
                outputs = model(x_single)
                logits = outputs.logits
                logits_resized = nn.functional.interpolate(
                    logits, size=img_size, mode="bilinear", align_corners=False
                )
                inference_times.append(time.time() - t0)

                pred_prob = torch.sigmoid(logits_resized).squeeze().cpu().numpy()
                pred_mask = (pred_prob >= 0.5).astype(np.uint8) * 255

                metrics = compute_segmentation_metrics(pred_mask, (y_single * 255).astype(np.uint8))
                val_metrics.append(metrics)

                # Save sample visualization
                img_id = img_ids[idx]
                vis_img = (x[idx].numpy().transpose(1, 2, 0) * 255).astype(np.uint8).copy()
                
                # Draw boundary overlays (Red = GT, Blue = Pred)
                contours_gt, _ = cv2.findContours((y_single > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contours_pred, _ = cv2.findContours((pred_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                cv2.drawContours(vis_img, contours_gt, -1, (0, 0, 255), 2)
                cv2.drawContours(vis_img, contours_pred, -1, (255, 0, 0), 2)
                
                cv2.imwrite(str(VIS_DIR / f"{img_id}_val_comparison.jpg"), vis_img)

    # Average metrics
    avg_dice = np.mean([m["dice"] for m in val_metrics])
    avg_iou = np.mean([m["iou"] for m in val_metrics])
    avg_prec = np.mean([m["precision"] for m in val_metrics])
    avg_rec = np.mean([m["recall"] for m in val_metrics])
    avg_inf_time = np.mean(inference_times) * 1000  # ms

    print("\n=== Validation Results ===")
    print(f"  Average Dice     : {avg_dice:.4f}")
    print(f"  Average IoU      : {avg_iou:.4f}")
    print(f"  Average Precision: {avg_prec:.4f}")
    print(f"  Average Recall   : {avg_rec:.4f}")
    print(f"  Average Inf Time : {avg_inf_time:.2f} ms")
    print("=" * 60)
    sys.stdout.flush()

    # 5. Generate experiment report
    generate_report(avg_dice, avg_iou, avg_prec, avg_rec, avg_inf_time, history, val_cases, train_cases, train_duration)


def generate_report(dice, iou, prec, rec, inf_time, history, val_cases, train_cases, duration):
    report_content = f"""# SegFormer Segmentation Model Experiment Report

**Date:** 2026-08-11  
**Framework:** Hugging Face Transformers  
**Configuration:**
- **SegFormer Variant:** SegformerForSemanticSegmentation (b0)
- **Backbone Encoder:** `mit-b0`
- **Pretrained Weights:** `nvidia/segformer-b0-finetuned-ade-512-512`
- **Number of Parameters:** 3,714,401
- **Image Size:** 256x256
- **Batch Size:** 4
- **Epochs:** 15
- **Learning Rate:** 1e-4
- **Optimizer:** AdamW
- **Loss Function:** Dice + BCE Loss
- **Random Seed:** 42
- **Training Samples:** {len(train_cases)} (8 manually verified, {len(train_cases)-8} auto pseudo-labels)
- **Validation Samples:** {len(val_cases)} (all manually verified)
- **Training Duration:** {duration:.2f} seconds

---

## 1. Training History

| Epoch | Train Loss | Val Loss |
| :---: | :---: | :---: |
"""
    for i in range(len(history["train_loss"])):
        report_content += f"| {i+1:02d} | {history['train_loss'][i]:.4f} | {history['val_loss'][i]:.4f} |\n"

    report_content += f"""
---

## 2. Evaluation Metrics on Manually Verified Validation Set

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Dice Coefficient** | **{dice:.4f}** | Measure of spatial overlap between prediction and target. |
| **Intersection over Union (IoU)** | **{iou:.4f}** | Area of overlap divided by area of union. |
| **Precision** | **{prec:.4f}** | Ratio of true positive pixels to all predicted positive pixels. |
| **Recall** | **{rec:.4f}** | Ratio of true positive pixels to all ground truth pixels. |
| **Inference Time** | **{inf_time:.2f} ms** | Time taken for single-image prediction on training hardware. |

---

## 3. Comparison Table: CNN Baseline vs. Transformer

| Model | Dice | IoU | Precision | Recall | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ (CNN)** | 0.7553 | 0.6081 | 0.6395 | 0.9278 | 304.86 ms |
| **SegFormer (Transformer)** | **{dice:.4f}** | **{iou:.4f}** | **{prec:.4f}** | **{rec:.4f}** | **{inf_time:.2f} ms** |

---

## 4. Visual Comparison Outputs
Comparison overlays showing Ground Truth contours (Red) vs. SegFormer predicted contours (Blue) are saved under:
`visualization/model_results/segformer/<image_id>_val_comparison.jpg`
"""

    report_path = PROJECT_ROOT / "reports" / "experiment_segformer.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Experiment report written to: {report_path}")
    sys.stdout.flush()


if __name__ == "__main__":
    train()
