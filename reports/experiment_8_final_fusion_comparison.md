# Experiment 8: Final Multi-Model Fusion Ablation Study Report

**Date:** 2026-08-11  
**Validation Split:** 4 Cases (`benchmarking_012` to `benchmarking_015`)

---

## 1. Segmentation Performance comparison

| Method | Dice | IoU | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| U-Net++ alone | 0.7535 | 0.6050 | 0.6715 | 0.8681 |
| SegFormer alone | 0.7371 | 0.5890 | 0.6382 | 0.8874 |
| Mask2Former alone | 0.7669 | 0.6293 | 0.7579 | 0.7991 |
| Equal-weight fusion | 0.7992 | 0.6679 | 0.7212 | 0.9077 |
| Confidence-weighted fusion | 0.7789 | 0.6418 | 0.6819 | 0.9241 |
| Boundary-aware instance fusion | 0.7568 | 0.6123 | 0.6480 | 0.9237 |

---

## 2. Tooth Instance Separation Rate

| Method | Separated Cases | Separation Rate | Valid Gap Cases |
| :--- | :---: | :---: | :---: |
| U-Net++ alone | 4 / 4 | 100.0% | 4 / 4 |
| SegFormer alone | 0 / 4 | 0.0% | 4 / 4 |
| Mask2Former alone | 4 / 4 | 100.0% | 4 / 4 |
| Equal-weight fusion | 3 / 4 | 75.0% | 4 / 4 |
| Confidence-weighted fusion | 0 / 4 | 0.0% | 4 / 4 |
| Boundary-aware instance fusion | 3 / 4 | 75.0% | 4 / 4 |

---

## 3. Downstream Distance Measurement MAE

This table reports the Mean Absolute Error (MAE) of four distance measurement methods compared to the ground-truth annotations' pixel gaps.

| Method | D_min MAE | D_perp MAE | D_median MAE | D_adaptive MAE |
| :--- | :---: | :---: | :---: | :---: |
| U-Net++ alone | 19.07 px | 11.43 px | 15.54 px | 10.35 px |
| SegFormer alone | 22.00 px | 17.32 px | 17.90 px | 18.93 px |
| Mask2Former alone | 12.21 px | 14.07 px | 9.49 px | 12.82 px |
| Equal-weight fusion | 16.95 px | 25.25 px | 26.34 px | 20.96 px |
| Confidence-weighted fusion | 22.00 px | 20.98 px | 18.14 px | 20.77 px |
| Boundary-aware instance fusion | 22.00 px | 18.39 px | 18.39 px | 19.55 px |

---

## 4. Primary Downstream Gap Measurement Error

Summary statistics of the absolute gap measurement error (in pixels) across the validation cases using the primary **Adaptive Diastema Measurement (D_adaptive)** method.

| Method | Mean Gap Error | Median Gap Error | Std |
| :--- | :---: | :---: | :---: |
| U-Net++ alone | 10.35 px | 9.65 px | 5.57 px |
| SegFormer alone | 18.93 px | 12.55 px | 12.72 px |
| Mask2Former alone | 12.82 px | 11.42 px | 4.91 px |
| Equal-weight fusion | 20.96 px | 19.48 px | 8.16 px |
| Confidence-weighted fusion | 20.77 px | 14.40 px | 12.10 px |
| Boundary-aware instance fusion | 19.55 px | 12.70 px | 12.47 px |
