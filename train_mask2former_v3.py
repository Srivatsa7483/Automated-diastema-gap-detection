"""
Mask2Former Augmented Training and Evaluation Script (Experiment 7)
Trains Mask2Former on the user-domain augmented dataset (37 cases).
Saves checkpoints separately under models/checkpoints/experiment_7/mask2former/.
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
from transformers import Mask2FormerForUniversalSegmentation, AutoImageProcessor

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
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "experiment_7" / "mask2former"
VIS_DIR = PROJECT_ROOT / "visualization" / "model_results" / "experiment_7" / "mask2former"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

from preprocessing.preprocess import preprocess_intraoral_image
from evaluation.metrics import compute_segmentation_metrics
from measurement import (
    compute_baseline_box_distance,
    compute_min_boundary_distance,
    compute_perpendicular_distance,
    compute_robust_median_distance,
    compute_adaptive_diastema_measurement
)


class ToothInstanceDatasetV3(Dataset):
    def __init__(self, cases, img_size=(256, 256)):
        self.cases = cases
        self.img_size = img_size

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

        # Resize masks to same padded scale
        scale = metadata["scale"]
        pad_w, pad_h = metadata["pad"]
        new_w, new_h = metadata["new_size"]

        resized_L = cv2.resize(mask_L, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        resized_R = cv2.resize(mask_R, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        padded_L = np.zeros(self.img_size, dtype=np.uint8)
        padded_L[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized_L

        padded_R = np.zeros(self.img_size, dtype=np.uint8)
        padded_R[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized_R

        return prep_img, padded_L, padded_R, img_id


def collate_fn(batch, processor):
    images = []
    mask_labels_batch = []
    class_labels_batch = []
    img_ids = []

    for img, mask_L, mask_R, img_id in batch:
        images.append(img)
        img_ids.append(img_id)
        
        mL = (mask_L > 0).astype(np.float32)
        mR = (mask_R > 0).astype(np.float32)
        
        mask_labels_batch.append(torch.stack([
            torch.from_numpy(mL),
            torch.from_numpy(mR)
        ]))
        
        class_labels_batch.append(torch.tensor([0, 0], dtype=torch.long))

    inputs = processor(
        images=images, 
        size={"height": 256, "width": 256}, 
        return_tensors="pt"
    )
    inputs["mask_labels"] = mask_labels_batch
    inputs["class_labels"] = class_labels_batch
    
    return inputs, img_ids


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
        box_left = (float(stat_L[0]), float(stat_L[1]), float(stat_L[0]+stat_L[2]), float(stat_L[1]+stat_L[3]))
        
        idx_R = valid_indices[1]
        mask_right[labels == idx_R] = 255
        stat_R = stats[idx_R]
        box_right = (float(stat_R[0]), float(stat_R[1]), float(stat_R[0]+stat_R[2]), float(stat_R[1]+stat_R[3]))
    elif len(valid_indices) == 1:
        idx = valid_indices[0]
        stat = stats[idx]
        x1 = stat[0]
        y1 = stat[1]
        w = stat[2]
        h = stat[3]
        mid_x = x1 + w // 2
        mask_left[labels == idx] = 255
        mask_left[:, mid_x:] = 0
        mask_right[labels == idx] = 255
        mask_right[:, :mid_x] = 0
        box_left = (float(x1), float(y1), float(mid_x), float(y1+h))
        box_right = (float(mid_x), float(y1), float(x1+w), float(y1+h))
        
    return mask_left, mask_right, box_left, box_right


def train():
    print("=" * 60)
    print("  MASK2FORMER AUGMENTED MODEL TRAINING (EXP 7)")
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
    processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-tiny-coco-instance")
    
    train_ds = ToothInstanceDatasetV3(train_cases, img_size=img_size)
    val_ds = ToothInstanceDatasetV3(val_cases, img_size=img_size)

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0, collate_fn=lambda b: collate_fn(b, processor))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda b: collate_fn(b, processor))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    sys.stdout.flush()

    model = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-tiny-coco-instance")
    model.to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    epochs = 5
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}
    
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, _ in train_loader:
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            inputs["mask_labels"] = [m.to(device) for m in inputs["mask_labels"]]
            inputs["class_labels"] = [c.to(device) for c in inputs["class_labels"]]
            
            optimizer.zero_grad()
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs["pixel_values"].size(0)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, _ in val_loader:
                inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                inputs["mask_labels"] = [m.to(device) for m in inputs["mask_labels"]]
                inputs["class_labels"] = [c.to(device) for c in inputs["class_labels"]]
                outputs = model(**inputs)
                loss = outputs.loss
                val_loss += loss.item() * inputs["pixel_values"].size(0)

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
    cases_report_data = []

    with torch.no_grad():
        for inputs, img_ids in val_loader:
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            for idx in range(inputs["pixel_values"].size(0)):
                x_single = inputs["pixel_values"][idx].unsqueeze(0)
                img_id = img_ids[idx]
                
                y_single_L = inputs["mask_labels"][idx][0].cpu().numpy()
                y_single_R = inputs["mask_labels"][idx][1].cpu().numpy()
                y_comb = np.logical_or(y_single_L > 0, y_single_R > 0).astype(np.uint8) * 255
                
                t0 = time.time()
                outputs = model(pixel_values=x_single)
                result = processor.post_process_instance_segmentation(outputs, threshold=0.3, target_sizes=[img_size])[0]
                inf_time = (time.time() - t0) * 1000.0  # ms
                
                pred_masks = []
                for segment in result["segments_info"]:
                    mask_id = segment["id"]
                    binary_mask = (result["segmentation"] == mask_id).cpu().numpy().astype(np.uint8) * 255
                    pred_masks.append(binary_mask)
                    
                teeth_separated = False
                predicted_gap = 0.0
                d_min = 1.0
                d_perp = 0.0
                d_median = 5.1
                d_adaptive = 0.0
                
                pred_L = np.zeros(img_size, dtype=np.uint8)
                pred_R = np.zeros(img_size, dtype=np.uint8)
                box_L = (0.0, 0.0, 0.0, 0.0)
                box_R = (0.0, 0.0, 0.0, 0.0)
                
                if len(pred_masks) >= 2:
                    teeth_separated = True
                    centroids = []
                    for m in pred_masks:
                        _, _, _, c = cv2.connectedComponentsWithStats(m)
                        centroids.append(c[1][0] if len(c) > 1 else 0)
                    sorted_indices = np.argsort(centroids)
                    pred_L = pred_masks[sorted_indices[0]]
                    pred_R = pred_masks[sorted_indices[1]]
                    
                    final_box_L = get_bbox_from_binary_mask(pred_L)
                    final_box_R = get_bbox_from_binary_mask(pred_R)
                    
                    predicted_gap = compute_baseline_box_distance(final_box_L, final_box_R)["distance_px"]
                    d_min = compute_min_boundary_distance(pred_L, pred_R)["distance_px"]
                    d_perp = compute_perpendicular_distance(pred_L, pred_R)["distance_px"]
                    d_median = compute_robust_median_distance(pred_L, pred_R)["distance_px"]
                    d_adaptive = compute_adaptive_diastema_measurement(pred_L, pred_R, final_box_L, final_box_R)["distance_px"]
                else:
                    pred_comb = pred_masks[0] if len(pred_masks) == 1 else np.zeros(img_size, dtype=np.uint8)
                    pred_L, pred_R, box_L, box_R = split_mask_to_left_right(pred_comb)
                    predicted_gap = compute_baseline_box_distance(box_L, box_R)["distance_px"]
                    d_min = compute_min_boundary_distance(pred_L, pred_R)["distance_px"]
                    d_perp = compute_perpendicular_distance(pred_L, pred_R)["distance_px"]
                    d_median = compute_robust_median_distance(pred_L, pred_R)["distance_px"]
                    d_adaptive = compute_adaptive_diastema_measurement(pred_L, pred_R, box_L, box_R)["distance_px"]
                    
                combined_pred_mask = np.logical_or(pred_L > 0, pred_R > 0).astype(np.uint8) * 255
                metrics = compute_segmentation_metrics(combined_pred_mask, y_comb)
                metrics["image_id"] = img_id
                metrics["inference_time_ms"] = inf_time
                metrics["teeth_separated"] = teeth_separated
                val_metrics.append(metrics)
                
                cases_report_data.append({
                    "image_id": img_id,
                    "teeth_separated": teeth_separated,
                    "predicted_gap": predicted_gap,
                    "d_min": d_min,
                    "d_perp": d_perp,
                    "d_median": d_median,
                    "d_adaptive": d_adaptive,
                    "dice": metrics["dice"],
                    "iou": metrics["iou"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "inference_time_ms": inf_time
                })
                
                # Visualizations
                prep_img = (x_single.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                vis_img = prep_img.copy()
                contours_gt, _ = cv2.findContours(y_comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contours_pred, _ = cv2.findContours(combined_pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                panel_orig = vis_img.copy()
                cv2.drawContours(panel_orig, contours_gt, -1, (0, 255, 0), 1)
                panel_pred = vis_img.copy()
                cv2.drawContours(panel_pred, contours_pred, -1, (0, 0, 255), 1)
                
                panel_boxes = vis_img.copy()
                if teeth_separated:
                    cv2.rectangle(panel_boxes, (int(final_box_L[0]), int(final_box_L[1])), (int(final_box_L[2]), int(final_box_L[3])), (255, 0, 0), 1)
                    cv2.rectangle(panel_boxes, (int(final_box_R[0]), int(final_box_R[1])), (int(final_box_R[2]), int(final_box_R[3])), (0, 255, 255), 1)
                    
                row = np.hstack([panel_orig, panel_pred, panel_boxes])
                cv2.imwrite(str(VIS_DIR / f"{img_id}_comparison.png"), row)

    # Save metrics JSON
    metrics_path = CHECKPOINT_DIR / "val_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(cases_report_data, f, indent=2)
        
    dices = [m["dice"] for m in val_metrics]
    ious = [m["iou"] for m in val_metrics]
    precs = [m["precision"] for m in val_metrics]
    recs = [m["recall"] for m in val_metrics]
    times = [m["inference_time_ms"] for m in val_metrics]
    seps = sum(1 for m in val_metrics if m["teeth_separated"])
    
    print("\nMask2Former Validation Averages:")
    print(f"  Dice      : {np.mean(dices):.4f}")
    print(f"  IoU       : {np.mean(ious):.4f}")
    print(f"  Precision : {np.mean(precs):.4f}")
    print(f"  Recall    : {np.mean(recs):.4f}")
    print(f"  Separated : {seps} / {len(val_metrics)}")
    print(f"  Latency   : {np.mean(times):.2f} ms")
    sys.stdout.flush()

if __name__ == "__main__":
    train()
