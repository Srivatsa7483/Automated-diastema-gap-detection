# Model Experimentation and Training Plan

This document outlines the training architecture, experiment configurations, and evaluation strategy for candidate tooth segmentation models (U-Net++, SegFormer, and Mask2Former).

---

## 1. Modular Model Interface Compliance

All models comply with the standardized interface defined in `models/segmentation/base_segmenter.py`:
- `load_model(weights_path)`: Loads weights into memory and prepares inference.
- `predict(image)`: Accepts an LAB-CLAHE preprocessed image array (640x640) and returns predicted masks.
- `get_masks()`: Exposes predicted binary tooth masks.
- `get_confidence()`: Returns prediction confidence scores.

This modularity allows dynamic model switching and ensures preprocessing logic is unified.

---

## 2. Training and Splitting Strategy (No Data Leakage)

Due to the extremely limited clinical ground-truth data, conventional splitting is prohibited. 

### Separation Rules:
1. **Pretraining Set:** 23 acceptable auto-generated pseudo-labels.
2. **Fine-Tuning Set:** 12 manually verified pseudo-label cases.
3. **Protected Evaluation Set:** 4 original ground-truth cases (with physical mm values).
   - *This set is strictly kept unseen during training and parameter tuning to prevent overfitting.*

---

## 3. Scheduled Experiments

### Experiment 1: U-Net++ Baseline
- **Architecture:** CNN-based nested U-Net (`UNetPlusPlusSegmenter`).
- **Encoder:** `efficientnet-b2` (pretrained on ImageNet).
- **Resolution:** 512x512.
- **Epochs:** 40.
- **Learning Rate:** 1e-4 (Adam optimizer).
- **Segmentation Loss:** Dice + Binary Cross Entropy (BCE).
- **Target Metrics:** Dice coefficient and IoU evaluated on the verified subset.

### Experiment 2: SegFormer
- **Architecture:** Transformer encoder with MLP decoder (`SegFormerSegmenter`).
- **Weights:** `nvidia/segformer-b2-finetuned-ade-512-512`.
- **Resolution:** 512x512.
- **Epochs:** 30.
- **Learning Rate:** 5e-5.
- **Target Metrics:** Semantic overlap metrics on verified incisor regions.

### Experiment 3: Mask2Former
- **Architecture:** Masked-attention query-based universal segmenter (`Mask2FormerSegmenter`).
- **Weights:** `facebook/mask2former-swin-tiny-coco-instance`.
- **Resolution:** 640x640.
- **Epochs:** 30.
- **Learning Rate:** 1e-5.
- **Target Metrics:** Instance segment matching of left/right incisor teeth.

---

## 4. Controlled Model Fusion Research

Once individual model results are compiled, we will evaluate the following fusion strategies:
1. **Probability Averaging:** Average soft probability maps before thresholding.
2. **Confidence-Weighted Averaging:** Weight probability maps based on per-model confidence score.
3. **Boundary-Aware Fusion:** Weight predictions by contour sharpness.
4. **Consensus Voting:** Strict intersection where pixels are classified as tooth only if all models agree.
