# U-Net++ Baseline Segmentation Model Experiment Report

**Date:** 2026-08-11  
**Framework:** segmentation_models_pytorch (PyTorch)  
**Configuration:**
- **Image Size:** 256x256
- **Batch Size:** 4
- **Epochs:** 15
- **Learning Rate:** 1e-4
- **Optimizer:** Adam
- **Loss Function:** Dice + BCE Loss
- **Random Seed:** 42
- **Training Samples:** 31 (8 manually verified, 23 auto pseudo-labels)
- **Validation Samples:** 4 (all manually verified)

---

## 1. Training History

| Epoch | Train Loss | Val Loss |
| :---: | :---: | :---: |
| 01 | 1.9580 | 1.5167 |
| 02 | 1.7059 | 1.4860 |
| 03 | 1.5229 | 1.4833 |
| 04 | 1.3741 | 1.6370 |
| 05 | 1.2759 | 1.5453 |
| 06 | 1.2294 | 1.4340 |
| 07 | 1.1932 | 1.3319 |
| 08 | 1.1651 | 1.2941 |
| 09 | 1.1402 | 1.2623 |
| 10 | 1.1152 | 1.2341 |
| 11 | 1.0996 | 1.2254 |
| 12 | 1.0778 | 1.2003 |
| 13 | 1.0711 | 1.2098 |
| 14 | 1.0541 | 1.1895 |
| 15 | 1.0381 | 1.1985 |

---

## 2. Evaluation Metrics on Manually Verified Validation Set

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Dice Coefficient** | **0.7553** | Measure of spatial overlap between prediction and target. |
| **Intersection over Union (IoU)** | **0.6081** | Area of overlap divided by area of union. |
| **Precision** | **0.6395** | Ratio of true positive pixels to all predicted positive pixels. |
| **Recall** | **0.9278** | Ratio of true positive pixels to all ground truth pixels. |
| **Inference Time** | **304.86 ms** | Time taken for single-image prediction on training hardware. |

---

## 3. Important Observations and Limitations

- **Generalization Warning:** The model was validated on only 4 manually verified cases. Do **NOT** claim generalizable accuracy from this prototype baseline.
- **Label Constraint:** Pretraining was performed on automatically generated pseudo-labels (`AUTO_GOOD` / `AUTO_ACCEPTABLE`). Some boundary mismatches may exist.
- **Protected Set Preservation:** The 4 original ground-truth clinical cases (3.0mm, 1.0mm, 2.0mm, 2.5mm) were **NOT** used for model training or parameter tuning. They remain strictly reserved for the final measurement evaluation.

---

## 4. Visual Comparison Outputs
Comparison overlays showing Ground Truth contours (Red) vs. U-Net++ predicted contours (Blue) are saved under:
`visualization/model_results/unetplusplus/<image_id>_val_comparison.jpg`
