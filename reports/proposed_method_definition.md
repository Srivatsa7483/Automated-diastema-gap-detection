# Proposed Diastema Detection & Measurement Method Definition

This document defines the research contribution and the architecture of the proposed automated diastema measurement pipeline.

---

## 1. Unified Proposed Architecture

The proposed method combines object detection, semantic segmentation, instance segmentation, and boundary distance mapping into a unified pipeline:

```mermaid
graph TD
    A[Raw Frontal Intraoral Image] --> B[YOLO11 Region Proposal]
    B --> C[Central Incisor BBox Crop]
    C --> D1[U-Net++ Semantic Segmenter]
    C --> D2[SegFormer Semantic Segmenter]
    C --> D3[Mask2Former Instance Segmenter]
    D1 & D2 --> E[Ensembled Semantic Probability Maps]
    D3 --> F[Instance Anchors Left & Right]
    E & F --> G[Boundary-Aware Instance Fusion]
    G --> H[Separated High-Resolution Incisor Masks]
    H --> I[Geometric Gap Measurement Engine]
    I --> J[Adaptive Diastema Measurement mm/px]
```

---

## 2. Pipeline Component Breakdown

1. **YOLO11 Region Proposal:** Proposes tight bounding boxes enclosing the two central incisors, isolating the region of interest and discarding distracting background structures (cheeks, lips, gums).
2. **U-Net++ Semantic Segmenter:** Resolves high-resolution pixel-level tooth contours.
3. **SegFormer Semantic Segmenter:** Captures global transformer context to prevent local edge bleeding.
4. **Mask2Former Instance Segmenter:** Provides instance-level tooth anchors (separating the left and right incisors).
5. **Boundary-Aware Instance Fusion:** Computes the L2 distance transforms from the Mask2Former instance anchors and maps the ensembled semantic pixels to the nearest anchor, preventing the segmenters from merging adjacent teeth.
6. **Geometric Gap Measurement Engine:** Calculates the minimum adaptive distance between the distal boundaries of the left and right incisors in the local interdental region.

---

## 3. Research Contribution Statement

The primary contribution of this work is the **Boundary-Aware Instance Fusion mechanism**. 

Traditional semantic segmentation networks trained on small datasets tend to bleed across boundaries, resulting in touching or merged objects. While instance segmenters (like Mask2Former) resolve object identities, they lack the sharp, boundary-conforming details of deep CNNs. 

Our fusion mechanism solves this by treating the instance segmentation as a spatial prior map and the semantic segmentations as a high-fidelity pixel pool. By resolving the nearest-instance boundary using distance transform fields, it prevents adjacent teeth from merging and enables reliable, automated downstream interdental gap measurement.
