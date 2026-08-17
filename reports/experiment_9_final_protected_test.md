# Experiment 9 -- Final Frozen Protected Clinical Evaluation

**Date:** 2026-08-12 02:18 UTC  
**Pipeline:** Boundary-Aware Instance Fusion (FROZEN -- Experiment 8 selection)  
**Checkpoints:** `models/checkpoints/experiment_7/`  
**YOLO11:** `models/checkpoints/yolo11/best.pt`

---

## 1. Frozen Pipeline

```
Intraoral Image
      |
Preprocessing (256x256, CLAHE=True, Bilateral Denoise=True)
      |
YOLO11 Region Proposal (best.pt, conf threshold default)
      |
 +------------------+------------------+------------------+
 |                  |                  |                  |
U-Net++         SegFormer          Mask2Former
Semantic         Semantic           Instance
(thresh=0.5)    (thresh=0.5)       (thresh=0.3)
 +------------------+------------------+
                    |
       Boundary-Aware Instance Fusion
       P_semantic = 0.5*UNet + 0.5*SF
       Assign each pixel to nearest M2F instance
       via L2 distance transform
                    |
       Left + Right Incisor Masks
                    |
       5-Method Geometric Measurement
       (D_box, D_min, D_perp, D_median, D_adaptive)
```

All parameters frozen from Experiment 8. No modification made.

---

## 2. Test Dataset

| Case | Ground Truth | Image File |
|------|-------------|------------|
| case_01_3mm | 3.0 mm | case_01_3mm.jpg |
| case_02_1mm | 1.0 mm | case_02_1mm.jpg |
| case_03_2mm | 2.0 mm | case_03_2mm.jpg |
| case_04_2_5mm | 2.5 mm | case_04_2_5mm.jpg |

These four cases were **never used** for training, validation, model selection, fusion selection, or parameter tuning.

---

## 3. Detection Results

| Case | Num Detections | Status | Best Confidence |
|------|----------------|--------|----------------|
| case_01_3mm | 0 | fallback_whole_image | N/A |
| case_02_1mm | 0 | fallback_whole_image | N/A |
| case_03_2mm | 0 | fallback_whole_image | N/A |
| case_04_2_5mm | 0 | fallback_whole_image | N/A |

---

## 4. Segmentation Results

| Case | U-Net++ (pixels) | SegFormer (pixels) | M2F Instances | Separated |
|------|-----------------|-------------------|---------------|-----------|
| case_01_3mm | YES | YES | 3 | YES |
| case_02_1mm | YES | YES | 3 | YES |
| case_03_2mm | YES | YES | 5 | YES |
| case_04_2_5mm | YES | YES | 2 | YES |

---

## 5. Instance Separation

| Case | Separation Result |
|------|------------------|
| case_01_3mm | YES — naturally |
| case_02_1mm | YES — naturally |
| case_03_2mm | YES — naturally |
| case_04_2_5mm | YES — naturally |

---

## 6. Measurement Results (pixels)

| Case | D_box | D_min | D_perp | D_median | D_adaptive |
|------|-------|-------|--------|----------|------------|
| case_01_3mm | 41.00 | 42.00 | 41.39 | 44.18 | 41.77 |
| case_02_1mm | 0.00 | 1.00 | 0.05 | 5.39 | 0.85 |
| case_03_2mm | 0.00 | 1.00 | 23.62 | 5.39 | 13.98 |
| case_04_2_5mm | 0.00 | 1.00 | 0.93 | 5.10 | 2.40 |

D_adaptive is the primary proposed measurement method.

---

## 7. Error Analysis

### 7a. Calibration Inspection

> **WARNING: No defensible independent physical calibration was found for any of the four images.**

- **case_01_3mm.jpg**: JFIF DPI metadata found (240). Camera nominal DPI metadata does NOT represent physical imaging scale for intraoral photographs (focal distance and sensor FOV are not controlled). -> CALIBRATION NON-DEFENSIBLE.
- **case_02_1mm.jpg**: JFIF APP0 present but units=aspect_ratio (no physical density). No defensible calibration.
- **case_03_2mm.jpg**: JFIF APP0 present but units=aspect_ratio (no physical density). No defensible calibration.
- **case_04_2_5mm.jpg**: JFIF APP0 present but units=aspect_ratio (no physical density). No defensible calibration.

Using the four GT mm values to derive a conversion factor would be information leakage.
Pixel gap values cannot be defensibly converted to millimetres.

### 7b. Comparison Table

| Case | Ground Truth (mm) | D_adaptive (px) | Predicted mm | Absolute Error |
|------|-------------------|----------------|--------------|----------------|
| case_01_3mm | 3.0 | 41.77 | N/A* | N/A* |
| case_02_1mm | 1.0 | 0.85 | N/A* | N/A* |
| case_03_2mm | 2.0 | 13.98 | N/A* | N/A* |
| case_04_2_5mm | 2.5 | 2.40 | N/A* | N/A* |

*N/A = no defensible independent calibration. Physical mm error cannot be computed.*

### 7c. Pixel-Space Summary Statistics (D_adaptive)

| Statistic | Value |
|-----------|-------|
| Mean | 14.75 px |
| Std | 16.41 px |
| Min | 0.85 px |
| Max | 41.77 px |

GT range: 1.0 -- 3.0 mm  
Pixel range: 0.8 -- 41.8 px

### 7d. Rank-Order Consistency (qualitative check without calibration)

Rank-order of predicted pixel gaps is INCONSISTENT with ground-truth mm ordering.

---

## 8. Failure Cases

- **case_01_3mm**: YOLO11 detected 0 boxes — fallback to whole image ROI.
- **case_02_1mm**: YOLO11 detected 0 boxes — fallback to whole image ROI.
- **case_03_2mm**: YOLO11 detected 0 boxes — fallback to whole image ROI.
- **case_04_2_5mm**: YOLO11 detected 0 boxes — fallback to whole image ROI.

---

## 9. Final System Decision

The **final proposed method** remains **Boundary-Aware Instance Fusion** as established in Experiment 8.

This experiment is **evaluation only**. No architecture change, weight change, threshold change,
or fusion modification has been or will be made based on these results.
Any identified improvement must be documented as **Future Work**.

---

## 10. Future Work

- **Physical calibration**: Acquire images with a visible calibration object (ruler, standard probe)
  to enable defensible mm-level error computation.
- **Larger test set**: Four cases is the minimum; future work should expand to N >= 20 cases.
- **Domain adaptation**: If imaging protocol differs from training data, adaptation should be explored.
