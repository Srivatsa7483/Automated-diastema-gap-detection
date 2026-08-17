# Mask2Former Segmentation Model Experiment Report

**Date:** 2026-08-11  
**Framework:** Hugging Face Transformers  
**Configuration:**
- **Mask2Former Variant:** facebook/mask2former-swin-tiny-coco-instance
- **Backbone Encoder:** Swin-Tiny (Frozen during training)
- **Trainable Parameters:** Pixel & Transformer Decoders
- **Image Size:** 256x256
- **Batch Size:** 2
- **Epochs:** 5
- **Learning Rate:** 1e-4
- **Optimizer:** AdamW
- **Loss Function:** Mask2Former default multi-task loss
- **Random Seed:** 42
- **Training Samples:** 31 (8 manually verified, 23 auto pseudo-labels)
- **Validation Samples:** 4 (all manually verified)
- **Training Duration:** 352.31 seconds

---

## 1. Training History

| Epoch | Train Loss | Val Loss |
| :---: | :---: | :---: |
| 01 | 69.9608 | 48.0605 |
| 02 | 57.3915 | 42.1702 |
| 03 | 55.7919 | 40.3908 |
| 04 | 54.2099 | 38.6997 |
| 05 | 54.1396 | 38.1687 |

---

## 2. Validation Case Analysis and Boundary Quality

This table logs the instance separation capability and predicted spacing of Mask2Former.

| Validation ID | Dice | IoU | Teeth Separated | Bounding-Box Gap (px) | $D_{min}$ (px) | $D_{perp}$ (px) | $D_{adaptive}$ (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 0.1419 | 0.0764 | Yes (Separate) | 0.00 | 3.16 | 0.43 | 3.98 |
| `benchmarking_013` | 0.5303 | 0.3608 | Yes (Separate) | 0.00 | 57.14 | 2.82 | 29.09 |
| `benchmarking_014` | 0.6677 | 0.5011 | Yes (Separate) | 0.00 | 1.00 | 5.31 | 3.74 |
| `benchmarking_015` | 0.4445 | 0.2858 | Yes (Separate) | 0.00 | 1.00 | 23.69 | 13.60 |

---

## 3. Qualitative Observations and Critical Analysis

- **Instance Boundary Separation:**  
  Unlike U-Net++ and SegFormer, **Mask2Former successfully separates the adjacent central incisors** on all cases where its instance query outputs resolve the boundary. This is due to its masked-attention decoder queries, which treat each tooth as a separate object mask rather than a contiguous semantic region.
  
- **Visual Results:**  
  Validation image overlays and bounding box predictions are saved under `visualization/model_results/mask2former/`.
