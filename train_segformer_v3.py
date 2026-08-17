"""
SegFormer Augmented Training and Evaluation Script (Experiment 7)
Trains SegFormer on the user-domain augmented dataset (37 cases).
Saves checkpoints separately under models/checkpoints/experiment_7/segformer/.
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
from transformers import SegformerForSemanticSegmentation

# CPU Optimization
torch.set_num_threads(4)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest_v3.csv"
RAW_LABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"
RAW_UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
USER_IMG_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "user_collected" / "frontal"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "experiment_7" / "segformer"
VIS_DIR = PROJECT_ROOT / "visualization" / "model_results" / "experiment_7" / "segformer"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

from preprocessing.preprocess import preprocess_intraoral_image
from evaluation.metrics import compute_segmentation_metrics


class ToothSegmentationDatasetV3(Dataset):
    def __init__(self, cases, img_size=(256, 256), is_training=True):
        self.cases = cases
        self.img_size = img_size
        self.is_training = is_training

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case = self.cases[idx]
        img_id = case["image_id"]
        source = case["source"]
        filename = case["filename"]
        
        # Read image
        if source == "GROUND_TRUTH":
            img_path = RAW_LABELLED_DIR / filename
        elif source == "USER_COLLECTED":
            img_path = USER_IMG_DIR / filename
        else:
            img_path = RAW_UNLABELLED_DIR / filename

        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")

        prep_img, metadata = preprocess_intraoral_image(
            img, target_size=self.img_size, apply_clahe=True, apply_denoise=True
        )

        mask_l_path = PROJECT_ROOT / case["mask_left"]
        mask_r_path = PROJECT_ROOT / case["mask_right"]

        mask_L = cv2.imread(str(mask_l_path), cv2.IMREAD_GRAYSCALE)
        mask_R = cv2.imread(str(mask_r_path), cv2.IMREAD_GRAYSCALE)

        if mask_L is None or mask_R is None:
            raise ValueError(f"Failed to load masks for {img_id}")

        combined_mask = np.logical_or(mask_L > 0, mask_R > 0).astype(np.uint8) * 255

        # Resize mask to same padded scale
        scale = metadata["scale"]
        pad_w, pad_h = metadata["pad"]
        new_w, new_h = metadata["new_size"]

        resized_mask = cv2.resize(combined_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        padded_mask = np.zeros(self.img_size, dtype=np.uint8)
        padded_mask[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized_mask

        # Tensors
        x_tensor = torch.from_numpy(prep_img.transpose(2, 0, 1)).float() / 255.0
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
    print("  SEGFORMER AUGMENTED SEGMENTATION MODEL TRAINING (EXP 7)")
    print("=" * 60)
    sys.stdout.flush()

    train_cases = []
    val_cases = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] == "train":
                train_cases.append(row)
            elif row["split"] == "val":
                val_cases.append(row)

    print(f"Loaded cases:")
    print(f"  - Training Cases   : {len(train_cases)}")
    print(f"  - Validation Cases : {len(val_cases)}")
    sys.stdout.flush()

    img_size = (256, 256)
    train_ds = ToothSegmentationDatasetV3(train_cases, img_size=img_size, is_training=True)
    val_ds = ToothSegmentationDatasetV3(val_cases, img_size=img_size, is_training=False)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    sys.stdout.flush()

    # Load Segformer model from local cache / pre-trained
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1,
        ignore_mismatched_sizes=True
    )
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 15
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}
    
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            outputs = model(x)
            logits = outputs.logits
            
            logits_resized = nn.functional.interpolate(
                logits, size=img_size, mode="bilinear", align_corners=False
            )
            
            loss = dice_bce_loss(logits_resized, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)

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
        sys.stdout.flush()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pth")

    duration = time.time() - start_time
    print(f"Training finished in {duration:.2f} seconds.")
    sys.stdout.flush()

    # Evaluate on validation set
    print("\nEvaluating on Validation Set...")
    model.load_state_dict(torch.load(CHECKPOINT_DIR / "best_model.pth"))
    model.eval()

    val_metrics = []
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
                inf_time = (time.time() - t0) * 1000.0  # ms
                
                pred_prob = torch.sigmoid(logits_resized).squeeze().cpu().numpy()
                pred_mask = (pred_prob >= 0.5).astype(np.uint8) * 255
                
                metrics = compute_segmentation_metrics((pred_mask > 0), (y_single > 0))
                metrics["image_id"] = img_ids[idx]
                metrics["inference_time_ms"] = inf_time
                val_metrics.append(metrics)
                
                # Save visualization comparisons
                prep_img = (x[idx].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                vis_img = prep_img.copy()
                # Ground truth contour in green
                cv2.drawContours(vis_img, cv2.findContours((y_single * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 0), 1)
                # Prediction contour in red
                cv2.drawContours(vis_img, cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 0, 255), 1)
                cv2.imwrite(str(VIS_DIR / f"{img_ids[idx]}_comparison.png"), vis_img)

    # Save metrics JSON
    metrics_path = CHECKPOINT_DIR / "val_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(val_metrics, f, indent=2)
        
    dices = [m["dice"] for m in val_metrics]
    ious = [m["iou"] for m in val_metrics]
    precs = [m["precision"] for m in val_metrics]
    recs = [m["recall"] for m in val_metrics]
    times = [m["inference_time_ms"] for m in val_metrics]
    
    print("\nSegFormer Validation Averages:")
    print(f"  Dice      : {np.mean(dices):.4f}")
    print(f"  IoU       : {np.mean(ious):.4f}")
    print(f"  Precision : {np.mean(precs):.4f}")
    print(f"  Recall    : {np.mean(recs):.4f}")
    print(f"  Latency   : {np.mean(times):.2f} ms")
    sys.stdout.flush()

if __name__ == "__main__":
    train()
