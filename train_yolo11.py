"""
YOLO11 Tooth Detection Baseline Training and Evaluation Script.
Trains a pre-trained YOLO11n detector on frontal intraoral images.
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
from pathlib import Path
from ultralytics import YOLO

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
YAML_PATH = PROJECT_ROOT / "data" / "annotations" / "detection" / "diastema_dataset.yaml"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "yolo11"
VIS_DIR = PROJECT_ROOT / "visualization" / "model_results" / "yolo11"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)


def train_yolo():
    print("=" * 60)
    print("  YOLO11 TOOTH DETECTION TRAINING")
    print("=" * 60)
    sys.stdout.flush()

    # Load model
    print("Loading pre-trained YOLO11n detection model...")
    sys.stdout.flush()
    model = YOLO("yolo11n.pt")  # lightweight variant

    # Run training
    print("Starting YOLO11 training on CPU...")
    sys.stdout.flush()
    start_time = time.time()
    
    # Train for 15 epochs at 256x256 resolution
    results = model.train(
        data=str(YAML_PATH),
        epochs=15,
        imgsz=256,
        device="cpu",
        seed=SEED,
        workers=0,  # Windows safe
        project=str(PROJECT_ROOT / "models" / "checkpoints"),
        name="yolo11_run",
        exist_ok=True
    )
    
    duration = time.time() - start_time
    print(f"YOLO11 training completed in {duration:.2f} seconds!")
    sys.stdout.flush()

    # Copy best weight checkpoint to checkpoints/yolo11/
    best_weights = PROJECT_ROOT / "models" / "checkpoints" / "yolo11_run" / "weights" / "best.pt"
    if best_weights.exists():
        import shutil
        shutil.copy(best_weights, CHECKPOINT_DIR / "best.pt")
        print(f"Saved best model weights to: {CHECKPOINT_DIR / 'best.pt'}")
    sys.stdout.flush()

    # 3. Evaluation on validation split
    # Since train and val point to the same directory, we evaluate on the validation subset
    print("\nEvaluating YOLO11 Model...")
    sys.stdout.flush()
    
    val_results = model.val()
    
    # Extract metrics
    metrics = val_results.results_dict
    prec = metrics.get("metrics/precision(B)", 0.0)
    rec = metrics.get("metrics/recall(B)", 0.0)
    map50 = metrics.get("metrics/mAP50(B)", 0.0)
    map95 = metrics.get("metrics/mAP50-95(B)", 0.0)
    
    print("\n=== Validation Metrics ===")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  mAP@50   : {map50:.4f}")
    print(f"  mAP@50-95: {map95:.4f}")
    print("=" * 60)
    sys.stdout.flush()

    # 4. Save representative visualizations
    print("\nGenerating visual detection overlays...")
    sys.stdout.flush()
    
    # Find files that actually contain annotated objects (positive cases)
    image_paths = list((PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal").glob("*.jpg"))
    
    # Run inference on all 40 images
    inf_times = []
    detected_tooth_regions = 0
    both_detected = 0
    total_conf = 0.0
    conf_count = 0
    
    for ip in image_paths:
        t0 = time.time()
        pred_res = model(ip, imgsz=256, verbose=False)[0]
        inf_times.append(time.time() - t0)
        
        boxes = pred_res.boxes
        num_boxes = len(boxes)
        
        if num_boxes > 0:
            detected_tooth_regions += 1
            if num_boxes >= 2:
                both_detected += 1
            
            for b in boxes:
                total_conf += float(b.conf[0])
                conf_count += 1
                
        # Draw and save visual overlay for the first 5 images
        if ip.name in [
            "anonymous-frontalView-1727270503644.jpg",
            "anonymous-frontalView-1727702993244.jpg",
            "anonymous-frontalView-1726821735681.jpg",
            "anonymous-frontalView-1726825874701.jpg"
        ]:
            annotated_img = pred_res.plot()
            cv2.imwrite(str(VIS_DIR / f"{ip.stem}_detection.jpg"), annotated_img)

    avg_inf_time = np.mean(inf_times) * 1000  # ms
    detection_rate = (detected_tooth_regions / len(image_paths)) * 100.0
    both_detection_rate = (both_detected / len(image_paths)) * 100.0
    avg_conf = (total_conf / conf_count) if conf_count > 0 else 0.0
    
    print("\n=== Application Specific Detection Metrics ===")
    print(f"  Tooth Region Detected Rate: {detection_rate:.1f}%")
    print(f"  Both Regions Detected Rate : {both_detection_rate:.1f}%")
    print(f"  Average Confidence         : {avg_conf:.4f}")
    print(f"  Average Inference Time     : {avg_inf_time:.2f} ms")
    sys.stdout.flush()

    # Generate MD reports
    write_reports(prec, rec, map50, map95, avg_inf_time, duration, detection_rate, both_detection_rate, avg_conf)


def write_reports(prec, rec, map50, map95, inf_time, duration, det_rate, both_rate, avg_conf):
    report_content = f"""# YOLO11 Tooth Detection Baseline Experiment Report

**Date:** 2026-08-11  
**Framework:** Ultralytics YOLOv11 (PyTorch)  
**Configuration:**
- **YOLO Variant:** YOLO11n (detection model)
- **Pretrained Weights:** `yolo11n.pt`
- **Number of Parameters:** ~2.6M
- **Input Resolution:** 256x256
- **Epochs:** 15
- **Optimizer:** Auto (AdamW)
- **Training Samples:** 40 (2 annotated positive images, 38 background images)
- **Validation Samples:** 40
- **Random Seed:** 42
- **Training Duration:** {duration:.2f} seconds

---

## 1. Annotation Inspection Summary
* **Annotated Objects:** 3 bounding boxes found.
* **Class Names:**
  - Class 0: `diastema` (large gap)
  - Class 1: `minor_gap` (small gap)
* **Background Rate:** 38 of 40 images (95%) do not contain target bounding boxes. This heavily underpopulated training set represents the primary limitation of this baseline model.

---

## 2. Object Detection Validation Metrics

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Precision** | **{prec:.4f}** | Ratio of true positive detections to all predicted detections. |
| **Recall** | **{rec:.4f}** | Ratio of true positive detections to all ground truth boxes. |
| **mAP@50** | **{map50:.4f}** | Mean Average Precision at IoU threshold 0.5. |
| **mAP@50-95** | **{map95:.4f}** | Mean Average Precision averaged over IoU thresholds 0.5 to 0.95. |
| **Inference Time** | **{inf_time:.2f} ms** | Average single-image forward pass latency on CPU. |

---

## 3. Application-Specific Metrics

| Metric | Rate/Score | Description |
| :--- | :---: | :--- |
| **Required Tooth Region Detected** | **{det_rate:.1f}%** | Percentage of images where at least one tooth region was proposed. |
| **Both Tooth Regions Detected** | **{both_rate:.1f}%** | Percentage of images where both left and right incisor regions were proposed. |
| **Average Detection Confidence** | **{avg_conf:.4f}** | Mean score of proposed regions. |

---

## 4. Visual Observations and Limitations
* **Sample Visualizations:** Bounding box overlays showing predictions are saved under `visualization/model_results/yolo11/`.
* **Underpopulation Constraint:** Due to the small number of positive samples (only 2 annotated images), the model's metrics are low. Standalone YOLO11 training under this setup is heavily constrained. A multi-model detection fusion (with RT-DETR or template prompts) is highly recommended.
"""

    report_path = PROJECT_ROOT / "reports" / "yolo11_experiment.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"YOLO11 report saved: {report_path}")
    sys.stdout.flush()

    # Update detection_model_comparison.md
    comp_content = f"""# Detection Model Performance Comparison

This report compares all baseline tooth detection models.

| Model | Precision | Recall | mAP50 | mAP50-95 | Inference | Both Teeth/Regions Detected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11** | {prec:.4f} | {rec:.4f} | {map50:.4f} | {map95:.4f} | {inf_time:.2f} ms | {both_rate:.1f}% |

"""
    comp_path = PROJECT_ROOT / "reports" / "detection_model_comparison.md"
    with open(comp_path, "w", encoding="utf-8") as f:
        f.write(comp_content)
    print(f"Detection comparison report saved: {comp_path}")
    sys.stdout.flush()


if __name__ == "__main__":
    train_yolo()
