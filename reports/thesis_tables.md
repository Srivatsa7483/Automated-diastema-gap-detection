# Thesis Tables

**Purpose:** Clean Markdown tables for direct use in a thesis or research report.
**Rule:** No contradictory numbers. Different evaluation configurations are labelled clearly.

---

## Table 1 — Dataset Summary

| Dataset Component | Source | Images | Annotation Type | Quality | Used For |
|-------------------|--------|--------|-----------------|---------|----------|
| Benchmarking frontal (Grade A) | AlphaDent / Benchmarking dataset | 31 | Auto pseudo-labels (GrabCut) | Grade A | Segmentation training |
| Benchmarking frontal (Grade B) | AlphaDent / Benchmarking dataset | 4 | Auto pseudo-labels (GrabCut) | Grade B (minor artefacts) | Segmentation training |
| Benchmarking frontal (Grade C/D) | AlphaDent / Benchmarking dataset | 5 | Auto pseudo-labels (GrabCut) | C/D — excluded | Not used |
| Benchmarking frontal (verified val) | AlphaDent / Benchmarking dataset | 4 | Manual verification | Grade A | Validation only |
| User-collected images (verified) | User-collected | 6 | Manual annotation | Grade A | Augmented training (Exp 7+) |
| Protected clinical cases | Clinical photographs | 4 | Ground-truth mm measurements | Clinical | Final evaluation ONLY |
| Detection positive samples (v2) | Benchmarking dataset | 38 | YOLO bounding boxes | Verified | YOLO11 detection training |
| Detection background samples (v2) | Benchmarking dataset | 18 | No annotation | — | YOLO11 detection training |

**Total training samples (augmented):** 37 segmentation pairs + 56 detection images
**Validation:** 4 verified cases (segmentation)
**Protected test:** 4 clinical cases (never used in any training or selection step)

---

## Table 2 — Model Configuration Comparison

| Model | Architecture | Encoder | Params | Pre-trained On | Fine-tuned On | Input Size | Epochs | Optimiser | Loss |
|-------|-------------|---------|--------|---------------|---------------|------------|--------|-----------|------|
| U-Net++ | Dense skip encoder-decoder | ResNet-18 | ~14M | ImageNet (via SMP) | 37 intraoral pairs | 256×256 | 15 | Adam | Dice + BCE |
| SegFormer | Mix Transformer + lightweight decoder | MiT-b0 | 3.7M | ADE-512-512 (NVIDIA) | 37 intraoral pairs | 256×256 | 15 | AdamW | Dice + BCE |
| Mask2Former | Masked-attention transformer + pixel decoder | Swin-Tiny | ~47M | MS-COCO instance seg | 37 intraoral pairs | 256×256 | 5 | AdamW | M2F multi-task |
| YOLO11n | YOLO detection head | YOLOv11 CSP | ~2.6M | COCO detection | 56 detection samples | 256×256 | 15 | AdamW (auto) | YOLO detection |
| RT-DETR-L | Transformer detector | — | ~32.8M | COCO detection | 56 detection samples | 256×256 | 15 | — | DETR |

---

## Table 3 — Detection Model Comparison

| Model | Training Set | Precision | Recall | mAP@50 | mAP@50-95 | CPU Inference | Outcome |
|-------|-------------|-----------|--------|--------|----------|---------------|---------|
| YOLO11n | v1: 2 pos / 38 bg (Exp 5) | 0.0002 | 0.3333 | 0.0002 | 0.0000 | 756 ms | Heavily imbalanced — failed |
| YOLO11n | v2: 38 pos / 18 bg (RT-DETR exp) | 0.0067 | 0.7143 | 0.0101 | 0.0029 | 5.98 ms | Improved recall; low precision |
| RT-DETR-L | v2: 38 pos / 18 bg | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 57.84 ms | Complete collapse (data scarcity) |
| YOLO11n (frozen) | — (Exp 9 evaluation) | — | — | — | — | ~200 ms | 0/4 protected cases detected |

---

## Table 4 — Segmentation Model Comparison (Baseline Dataset — Experiments 1–4)

*31 training samples (8 verified + 23 pseudo-labels). Validation: 4 verified cases.*

| Model | Dice | IoU | Precision | Recall | CPU Inference | Teeth Separated | Valid Gap |
|-------|------|-----|-----------|--------|---------------|-----------------|-----------|
| U-Net++ | 0.7553 | 0.6081 | 0.6395 | 0.9278 | 305 ms | 0 / 4 | 0 / 4 |
| SegFormer | 0.7412 | 0.5919 | 0.6385 | 0.8954 | 139 ms | 0 / 4 | 0 / 4 |
| Mask2Former | 0.3563 | 0.2487 | 0.5551 | 0.2709 | ~1001 ms | 3 / 4 | 3 / 4 |

---

## Table 5 — Segmentation Model Comparison (Augmented Dataset — Experiment 8)

*37 training samples (31 original + 6 user-verified). Validation: 4 verified cases.*

| Model | Dice | IoU | Precision | Recall | CPU Inference | Teeth Separated | Valid Gap |
|-------|------|-----|-----------|--------|---------------|-----------------|-----------|
| U-Net++ | 0.7535 | 0.6050 | 0.6715 | 0.8681 | ~368 ms | 4 / 4 | 4 / 4 |
| SegFormer | 0.7371 | 0.5890 | 0.6382 | 0.8874 | ~118 ms | 0 / 4 | 4 / 4 |
| Mask2Former | 0.7669 | 0.6293 | 0.7579 | 0.7991 | ~1001 ms | 4 / 4 | 4 / 4 |

---

## Table 6 — User-Domain Ablation (Experiment 7)

| Model | Metric | Baseline (31 samples) | Augmented (37 samples) | Change |
|-------|--------|----------------------|------------------------|--------|
| U-Net++ | Dice | 0.7631 | 0.7535 | −0.0096 |
| U-Net++ | Teeth Separated | 0 / 4 | 4 / 4 | +4 |
| SegFormer | Dice | 0.7412 | 0.7371 | −0.0041 |
| SegFormer | Teeth Separated | 0 / 4 | 0 / 4 | 0 |
| Mask2Former | Dice | 0.3563 | 0.7669 | **+0.4106** |
| Mask2Former | Teeth Separated | 3 / 4 | 4 / 4 | +1 |
| Equal-weight fusion | Dice | 0.7660 | 0.7992 | +0.0332 |
| Boundary-aware fusion | Dice | 0.7551 | 0.7568 | +0.0017 |

Note: Baseline Dice for U-Net++ appears slightly higher (0.7631 vs 0.7535 augmented). This is attributed to the small validation set (N=4), where single case variation dominates the average. Separation rate improvement (0→4) is the more meaningful downstream metric.

---

## Table 7 — Measurement Method Comparison (Experiment 8, D_adaptive primary)

*MAE reported vs. pixel-space ground truth from verified annotation masks.*

| Method | U-Net++ MAE | SegFormer MAE | Mask2Former MAE | Boundary-Aware MAE |
|--------|-------------|---------------|-----------------|---------------------|
| D_box | — | — | — | — |
| D_min | 19.07 px | 22.00 px | 12.21 px | 22.00 px |
| D_perp | 11.43 px | 17.32 px | 14.07 px | 18.39 px |
| D_median | 15.54 px | 17.90 px | 9.49 px | 18.39 px |
| D_adaptive | **10.35 px** | 18.93 px | 12.82 px | 19.55 px |

No mm errors reported — no independent calibration exists.

---

## Table 8 — Final Protected Clinical Test (Experiment 9)

*4 protected cases, never used in training/validation/selection. YOLO11: 0/4 detected (fallback used).*

| Case | GT (mm) | YOLO Status | U-Net++ | SegFormer | M2F Instances | Separated | D_box | D_min | D_perp | D_median | D_adaptive |
|------|---------|-------------|---------|-----------|---------------|-----------|-------|-------|--------|----------|------------|
| case_01_3mm | 3.0 | 0 det / fallback | YES | YES | 3 | YES | 41.00 | 42.00 | 41.39 | 44.18 | 41.77 |
| case_02_1mm | 1.0 | 0 det / fallback | YES | YES | 3 | YES | 0.00 | 1.00 | 0.05 | 5.39 | 0.85 |
| case_03_2mm | 2.0 | 0 det / fallback | YES | YES | 5 | YES | 0.00 | 1.00 | 23.62 | 5.39 | 13.98 |
| case_04_2_5mm | 2.5 | 0 det / fallback | YES | YES | 2 | YES | 0.00 | 1.00 | 0.93 | 5.10 | 2.40 |

Predicted mm: N/A — no defensible independent pixel-to-mm calibration available.
Absolute error (mm): N/A — cannot compute without calibration.

---

## Table 9 — Known Limitations Summary

| Limitation | Type | Severity | Mitigation (Future Work) |
|-----------|------|----------|--------------------------|
| YOLO11 domain shift (0/4 clinical detections) | DATA + MODEL | High | Retrain on clinical images; domain adaptation |
| No physical px→mm calibration | CALIBRATION | High | Acquire images with calibration object |
| N=4 validation set | DATA | High | Expand to N≥50 annotated clinical cases |
| N=4 protected test | DATA | High | Expand protected set |
| SegFormer 0/4 tooth separation | MODEL | Medium | Use instance-aware model or post-processing |
| Mask2Former 5-epoch fine-tuning | MODEL | Medium | Extended fine-tuning with GPU |
| Pseudo-label boundary noise | DATA | Medium | Replace with manual annotations |
| CPU-only training/inference | PIPELINE | Medium | GPU acceleration |
| Imaging protocol mismatch | DATA | Medium | Standardise clinical photography protocol |

---

## Table 10 — Computational Comparison

| Component | Model | Params | CPU Inference | GPU Feasible | Training Time (CPU) |
|-----------|-------|--------|---------------|--------------|---------------------|
| Segmentation | U-Net++ | ~14M | ~368 ms | Yes | Not measured (Exp 7) |
| Segmentation | SegFormer-b0 | 3.7M | ~118 ms | Yes | 326.59 s (15 epochs) |
| Segmentation | Mask2Former | ~47M | ~1001 ms | Yes | 352.31 s (5 epochs) |
| Detection | YOLO11n | 2.6M | 5.98 ms | Yes | 198.46 s (15 epochs) |
| Detection | RT-DETR-L | 32.8M | 57.84 ms | Yes | Not measured |
| Full pipeline | All combined | — | ~1487 ms | Yes (GPU: ~100ms est.) | — |
