# SegFormer Segmentation Model Experiment Report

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
- **Training Samples:** 31 (8 manually verified, 23 auto pseudo-labels)
- **Validation Samples:** 4 (all manually verified)
- **Training Duration:** 326.59 seconds

---

## 1. Training History

| Epoch | Train Loss | Val Loss |
| :---: | :---: | :---: |
| 01 | 1.4550 | 1.3652 |
| 02 | 1.3157 | 1.1951 |
| 03 | 1.2263 | 1.1622 |
| 04 | 1.1731 | 1.0871 |
| 05 | 1.1286 | 1.0384 |
| 06 | 1.0585 | 0.9932 |
| 07 | 1.0337 | 0.9645 |
| 08 | 0.9796 | 0.9558 |
| 09 | 0.9359 | 1.0460 |
| 10 | 0.9131 | 0.9196 |
| 11 | 0.8748 | 0.8635 |
| 12 | 0.8439 | 0.8846 |
| 13 | 0.8176 | 0.8919 |
| 14 | 0.8073 | 0.7860 |
| 15 | 0.7631 | 0.7619 |

---

## 2. Evaluation Metrics on Manually Verified Validation Set

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Dice Coefficient** | **0.7412** | Measure of spatial overlap between prediction and target. |
| **Intersection over Union (IoU)** | **0.5919** | Area of overlap divided by area of union. |
| **Precision** | **0.6385** | Ratio of true positive pixels to all predicted positive pixels. |
| **Recall** | **0.8954** | Ratio of true positive pixels to all ground truth pixels. |
| **Inference Time** | **138.52 ms** | Time taken for single-image prediction on training hardware. |

---

## 3. Comparison Table: CNN Baseline vs. Transformer

| Model | Dice | IoU | Precision | Recall | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ (CNN)** | 0.7553 | 0.6081 | 0.6395 | 0.9278 | 304.86 ms |
| **SegFormer (Transformer)** | **0.7412** | **0.5919** | **0.6385** | **0.8954** | **138.52 ms** |

---

## 4. Visual Comparison Outputs
Comparison overlays showing Ground Truth contours (Red) vs. SegFormer predicted contours (Blue) are saved under:
`visualization/model_results/segformer/<image_id>_val_comparison.jpg`
