# Final Architecture Document

**Project:** Automated Diastema Gap Detection and Measurement
**Pipeline:** Boundary-Aware Instance Fusion (FROZEN)
**Status:** Research prototype

---

## 1. Pipeline Overview

```
Input: Frontal Intraoral RGB Photograph
            |
            v
  [STAGE 1] Preprocessing
            |
            v
  [STAGE 2] YOLO11 Region Proposal
            |
     +------+------+
     |             |
     v             v
  ROI Crop     Fallback: Full Image
  (if detected)  (if 0 detections)
     |             |
     +------+------+
            |
            v
  [STAGE 3a] U-Net++ Semantic Segmentation
  [STAGE 3b] SegFormer Semantic Segmentation
  [STAGE 3c] Mask2Former Instance Segmentation
            |
            v
  [STAGE 4] Boundary-Aware Instance Fusion
            |
            v
  [STAGE 5] Left / Right Incisor Mask Extraction
            |
            v
  [STAGE 6] Geometric Gap Measurement Engine
            |
            v
  Output: Predicted Gap (pixels) + Visualisation
```

---

## 2. Module Descriptions

### Stage 1: Preprocessing

**Purpose:** Normalise image appearance and resize to a fixed resolution for model input.

**Operations (frozen parameters):**
1. **Bilateral Denoising** (sigmaColor=35, sigmaSpace=35, d=7): Edge-preserving denoising to reduce sensor noise and JPEG compression artefacts while preserving tooth boundaries.
2. **CLAHE Contrast Enhancement** (clipLimit=2.0, tileGridSize=8×8): Contrast-limited adaptive histogram equalisation on the LAB luminance channel to normalise intraoral illumination variations.
3. **Aspect-ratio-preserving resize + letterbox padding** to target size 256×256 px.

**Metadata preserved:** original size, scale factor, pad offsets — used for coordinate mapping back to original image space.

---

### Stage 2: YOLO11 Region Proposal

**Purpose:** Localise the central incisor region to crop a tight region of interest for downstream segmentation, excluding lips, cheeks, and gingival tissue.

**Model:** YOLO11n (`models/checkpoints/yolo11/best.pt`)
**Training:** 38 positive / 18 background frontal intraoral images, 15 epochs
**Inference threshold:** Ultralytics default confidence threshold

**Output:** Best bounding box (x1, y1, x2, y2) in original image coordinates.
**Fallback:** If 0 detections, the full image is used as the ROI (documented failure mode — observed in Experiment 9).

**Known limitation:** Domain shift between benchmarking training images and clinical test images caused 0 detections on all 4 protected clinical cases (Experiment 9).

---

### Stage 3a: U-Net++ Semantic Segmentation

**Purpose:** Generate a per-pixel binary tooth foreground probability map from the preprocessed ROI.

**Architecture:** U-Net++ with ResNet-18 encoder
**Parameters:** ~14M (encoder + skip connections + decoder)
**Training:** 37 augmented training samples, 15 epochs, Adam optimiser, Dice+BCE loss
**Checkpoint:** `models/checkpoints/experiment_7/unetplusplus/best_model.pth`
**Input:** 256×256×3 normalised tensor
**Output:** 256×256 sigmoid probability map (threshold 0.5 → binary mask)
**Validation Dice (Aug):** 0.7535
**Inference time (CPU):** ~368 ms

**Characteristic:** High recall (0.87), smooth boundaries, tends to merge adjacent teeth (boundary blending).

---

### Stage 3b: SegFormer Semantic Segmentation

**Purpose:** Generate a per-pixel tooth foreground probability map using global transformer context.

**Architecture:** SegFormer-b0 (Mix Transformer encoder, lightweight decoder)
**Parameters:** 3.7M
**Pretrained from:** nvidia/segformer-b0-finetuned-ade-512-512
**Training:** 37 augmented training samples, 15 epochs, AdamW, Dice+BCE loss
**Checkpoint:** `models/checkpoints/experiment_7/segformer/best_model.pth`
**Input:** 256×256×3 normalised tensor; logits upsampled to 256×256 via bilinear interpolation
**Output:** 256×256 sigmoid probability map (threshold 0.5 → binary mask)
**Validation Dice (Aug):** 0.7371
**Inference time (CPU):** ~118 ms

**Characteristic:** Faster inference, global context representation, consistently fails to separate adjacent teeth (0/4 in all experiments).

---

### Stage 3c: Mask2Former Instance Segmentation

**Purpose:** Generate instance-level binary masks for each tooth object as spatial separation anchors.

**Architecture:** Mask2Former (Swin-Tiny backbone, pixel + transformer decoder)
**Parameters:** ~47M
**Pretrained from:** facebook/mask2former-swin-tiny-coco-instance
**Training:** 37 augmented training samples, 5 epochs, AdamW, Mask2Former multi-task loss
**Checkpoint:** `models/checkpoints/experiment_7/mask2former/best_model.pth`
**Input:** 256×256×3 normalised tensor
**Instance threshold:** 0.3
**Output:** List of per-instance binary masks. Two highest-confidence instances (sorted left→right by centroid) used as tooth anchors.
**Validation Dice (Aug):** 0.7669
**Inference time (CPU):** ~1001 ms

**Characteristic:** Successfully separates adjacent incisors in 3–4/4 validation cases. Used as separation anchor, not as final mask.

---

### Stage 4: Boundary-Aware Instance Fusion

**Purpose:** Combine the high-resolution semantic coverage of U-Net++ and SegFormer with the instance-level separation anchors of Mask2Former.

**Algorithm (frozen):**

```python
# Step 1: Compute distance transforms from Mask2Former instance anchors
dist_L = cv2.distanceTransform((m2f_inst_L == 0).astype(uint8), DIST_L2, 3)
dist_R = cv2.distanceTransform((m2f_inst_R == 0).astype(uint8), DIST_L2, 3)

# Step 2: Compute semantic ensemble probability (50/50 fusion)
P_semantic = 0.5 * unet_prob + 0.5 * sf_prob
mask_semantic = (P_semantic >= 0.5)

# Step 3: Assign each semantic foreground pixel to nearest Mask2Former instance
fused_L[foreground & (dist_L < dist_R)] = 255   # closer to left anchor
fused_R[foreground & (dist_L >= dist_R)] = 255  # closer to right anchor
```

**Frozen parameters:** W_UNET=0.5, W_SF=0.5, P_threshold=0.5
**Output:** Two binary masks: fused_L (left incisor), fused_R (right incisor)
**Validation Dice:** 0.7568, Separation rate: 3/4 (75%)

---

### Stage 5: Left / Right Incisor Mask Extraction

**Purpose:** Extract bounding boxes from fused_L and fused_R for use in geometric measurement.

**Method:** Largest connected component bounding box extraction per fused mask.
**Output:** box_L = (x1, y1, x2, y2), box_R = (x1, y1, x2, y2) in 256×256 pixel space.

---

### Stage 6: Geometric Gap Measurement Engine

**Purpose:** Compute five geometric estimates of the interdental gap width from the fused masks.

| Method | Formula | Description |
|--------|---------|-------------|
| D_box | max(0, x1_R − x2_L) | Horizontal bounding box coordinate subtraction |
| D_min | min‖p_L − p_R‖₂ | Minimum Euclidean distance between proximal contour point sets |
| D_perp | ‖(p_R − p_L) · u_mid‖ | Distance projected along the interproximal midline |
| D_median | median of sampled row gaps | Multi-row sampling with IQR outlier rejection |
| D_adaptive | weighted(D_min, D_perp, D_median) | Adaptive fusion based on contour variance |

**Primary output:** D_adaptive (pixels)
**Unit:** pixels only — no mm conversion (no independent calibration)

---

## 3. Output

The pipeline produces:
- Per-case predicted gap distance in pixels (5 methods)
- Fused left and right tooth binary masks (256×256)
- 8-panel qualitative visualisation grid
- Severity classification (Closed / Mild / Moderate / Severe) if mm calibration were available

**Current limitation:** Physical mm measurement is not possible without an independent calibration reference in the image.
