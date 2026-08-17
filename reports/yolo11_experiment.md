# YOLO11 Tooth Detection Baseline Experiment Report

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
- **Training Duration:** 198.46 seconds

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
| **Precision** | **0.0002** | Ratio of true positive detections to all predicted detections. |
| **Recall** | **0.3333** | Ratio of true positive detections to all ground truth boxes. |
| **mAP@50** | **0.0002** | Mean Average Precision at IoU threshold 0.5. |
| **mAP@50-95** | **0.0000** | Mean Average Precision averaged over IoU thresholds 0.5 to 0.95. |
| **Inference Time** | **756.08 ms** | Average single-image forward pass latency on CPU. |

---

## 3. Application-Specific Metrics

| Metric | Rate/Score | Description |
| :--- | :---: | :--- |
| **Required Tooth Region Detected** | **0.0%** | Percentage of images where at least one tooth region was proposed. |
| **Both Tooth Regions Detected** | **0.0%** | Percentage of images where both left and right incisor regions were proposed. |
| **Average Detection Confidence** | **0.0000** | Mean score of proposed regions. |

---

## 4. Visual Observations and Limitations
* **Sample Visualizations:** Bounding box overlays showing predictions are saved under `visualization/model_results/yolo11/`.
* **Underpopulation Constraint:** Due to the small number of positive samples (only 2 annotated images), the model's metrics are low. Standalone YOLO11 training under this setup is heavily constrained. A multi-model detection fusion (with RT-DETR or template prompts) is highly recommended.
