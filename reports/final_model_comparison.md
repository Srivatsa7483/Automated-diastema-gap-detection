# Final Model Comparison

**Scope:** All models and fusion strategies evaluated across Experiments 1–8.
**Evaluation set:** 4 manually verified validation cases (benchmarking_012–015).
**Note:** All metrics are on the AUGMENTED dataset (Experiment 8) unless marked [BASE].

> [!WARNING]
> Metrics are from different experimental configurations. Dataset v1 (Exps 1–6) used 31 training samples.
> Dataset v2 augmented (Exps 7–8) used 37 training samples including 6 user-verified images.
> Do not directly compare BASE and AUG columns as if they used identical training data.

---

## 1. Segmentation Models

| Model | Dataset | Dice | IoU | Precision | Recall | Inference (CPU) | Params | Teeth Separated | Valid Gap Rate |
|-------|---------|------|-----|-----------|--------|-----------------|--------|-----------------|----------------|
| U-Net++ (ResNet-18) | Base [Exp 1] | 0.7553 | 0.6081 | 0.6395 | 0.9278 | 304.86 ms | ~14M | 0 / 4 | 0 / 4 |
| U-Net++ (ResNet-18) | Aug [Exp 8] | 0.7535 | 0.6050 | 0.6715 | 0.8681 | ~368 ms | ~14M | 4 / 4 | 4 / 4 |
| SegFormer-b0 | Base [Exp 2] | 0.7412 | 0.5919 | 0.6385 | 0.8954 | 138.52 ms | 3.7M | 0 / 4 | 0 / 4 |
| SegFormer-b0 | Aug [Exp 8] | 0.7371 | 0.5890 | 0.6382 | 0.8874 | ~118 ms | 3.7M | 0 / 4 | 4 / 4 |
| Mask2Former (Swin-T) | Base [Exp 3] | 0.3563 | 0.2487 | 0.5551 | 0.2709 | ~1001 ms | ~47M | 3 / 4 | 3 / 4 |
| Mask2Former (Swin-T) | Aug [Exp 8] | 0.7669 | 0.6293 | 0.7579 | 0.7991 | ~1001 ms | ~47M | 4 / 4 | 4 / 4 |

---

## 2. Detection Models

| Model | Dataset | Precision | Recall | mAP50 | mAP50-95 | Inference (CPU) | Params | Both Teeth Detected |
|-------|---------|-----------|--------|-------|----------|-----------------|--------|---------------------|
| YOLO11n | v1 [Exp 5] (2 pos / 38 bg) | 0.0002 | 0.3333 | 0.0002 | 0.0000 | 756.08 ms | ~2.6M | 0.0% |
| YOLO11n | v2 [RT-DETR exp] (38 pos / 18 bg) | 0.0067 | 0.7143 | 0.0101 | 0.0029 | 5.98 ms | ~2.6M | 0.0% |
| RT-DETR-L | v2 [RT-DETR exp] | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 57.84 ms | ~32.8M | 0.0% |
| YOLO11n (frozen) | Protected [Exp 9] | N/A | N/A | N/A | N/A | ~200 ms | ~2.6M | 0 / 4 cases |

---

## 3. Fusion Strategies (Augmented Models — Experiment 8)

| Method | Dice | IoU | Precision | Recall | Separated | Sep Rate | Gap Rate | D_adaptive MAE | Latency |
|--------|------|-----|-----------|--------|-----------|----------|----------|----------------|---------|
| U-Net++ alone | 0.7535 | 0.6050 | 0.6715 | 0.8681 | 4 / 4 | 100.0% | 4 / 4 | 10.35 px | ~368 ms |
| SegFormer alone | 0.7371 | 0.5890 | 0.6382 | 0.8874 | 0 / 4 | 0.0% | 4 / 4 | 18.93 px | ~118 ms |
| Mask2Former alone | 0.7669 | 0.6293 | 0.7579 | 0.7991 | 4 / 4 | 100.0% | 4 / 4 | 12.82 px | ~1001 ms |
| Equal-weight fusion | 0.7992 | 0.6679 | 0.7212 | 0.9077 | 3 / 4 | 75.0% | 4 / 4 | 20.96 px | ~1487 ms |
| Confidence-weighted fusion | 0.7789 | 0.6418 | 0.6819 | 0.9241 | 0 / 4 | 0.0% | 4 / 4 | 20.77 px | ~1487 ms |
| **Boundary-Aware Instance Fusion** | **0.7568** | **0.6123** | **0.6480** | **0.9237** | **3 / 4** | **75.0%** | **4 / 4** | **19.55 px** | **~1487 ms** |

---

## 4. Distance Measurement Methods — MAE vs Ground Truth (Augmented Models, Exp 8)

| Method | U-Net++ MAE | SegFormer MAE | Mask2Former MAE | Equal-W MAE | Conf-W MAE | Boundary-Aware MAE |
|--------|-------------|---------------|-----------------|-------------|------------|--------------------|
| D_box | N/A* | N/A* | N/A* | N/A* | N/A* | N/A* |
| D_min | 19.07 px | 22.00 px | 12.21 px | 16.95 px | 22.00 px | 22.00 px |
| D_perp | 11.43 px | 17.32 px | 14.07 px | 25.25 px | 20.98 px | 18.39 px |
| D_median | 15.54 px | 17.90 px | 9.49 px | 26.34 px | 18.14 px | 18.39 px |
| D_adaptive | 10.35 px | 18.93 px | 12.82 px | 20.96 px | 20.77 px | 19.55 px |

*D_box MAE not reported separately; included in D_adaptive composite.

> [!NOTE]
> All errors are in pixel units vs. pixel-space ground truth from annotated masks. No physical mm conversion exists.

---

## 5. Protected Clinical Test (Experiment 9 — FROZEN — No tuning from these results)

| Case | GT (mm) | D_box (px) | D_min (px) | D_perp (px) | D_median (px) | D_adaptive (px) | Separated | YOLO |
|------|---------|-----------|-----------|------------|--------------|----------------|-----------|------|
| case_01_3mm | 3.0 | 41.00 | 42.00 | 41.39 | 44.18 | 41.77 | YES | FAILED |
| case_02_1mm | 1.0 | 0.00 | 1.00 | 0.05 | 5.39 | 0.85 | YES | FAILED |
| case_03_2mm | 2.0 | 0.00 | 1.00 | 23.62 | 5.39 | 13.98 | YES | FAILED |
| case_04_2_5mm | 2.5 | 0.00 | 1.00 | 0.93 | 5.10 | 2.40 | YES | FAILED |

> [!CAUTION]
> YOLO11 failed (0 detections) on ALL four protected cases. Whole-image ROI fallback was used.
> No independent pixel-to-mm calibration exists. Physical mm error CANNOT be computed.
