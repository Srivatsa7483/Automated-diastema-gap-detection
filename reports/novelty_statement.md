# Novelty Statement

**Project:** Automated Diastema Gap Detection and Measurement from Intraoral Images
**Language:** Cautious academic language throughout

---

## 1. Context

This work investigated an automated pipeline for quantifying the interdental gap (diastema) between central incisors from frontal intraoral photographs. The pipeline integrates object detection, semantic segmentation, instance segmentation, and geometric gap measurement into a single prototype system.

The individual model architectures — U-Net++, SegFormer, Mask2Former, YOLO11 — are established methods published elsewhere. This work does not propose novel neural network architectures.

---

## 2. Proposed System-Level Contribution

The primary proposed contribution is the **integration architecture and the Boundary-Aware Instance Fusion mechanism** for the interdental gap measurement problem.

Specifically, this work proposed and investigated the following system-level design:

> Semantic segmenters (U-Net++, SegFormer) generate high-resolution per-pixel tooth probability maps that are accurate in coverage but tend to merge adjacent incisors into a single connected region. Instance segmenters (Mask2Former) resolve object-level identity but produce less detailed boundary contours. The proposed Boundary-Aware Instance Fusion mechanism attempts to combine these complementary properties: semantic probability maps provide fine-grained tooth coverage, while Mask2Former instance anchors provide L2 distance fields that spatially constrain semantic pixels to their respective tooth instances.

This fusion strategy was proposed for the specific problem of **adjacent-tooth boundary separation under limited annotated intraoral data**, and is, to the authors' knowledge, not described in prior literature for intraoral diastema measurement.

---

## 3. Investigated Research Questions

The following research questions were investigated:

1. **Do CNN-based and transformer-based segmenters differ in their tendency to merge adjacent tooth boundaries?** The experiments observed that U-Net++ (CNN) and SegFormer (transformer) both achieved similar Dice scores (~0.74–0.76) but differed substantially in tooth separation: U-Net++ separated 4/4 (augmented) while SegFormer separated 0/4 consistently.

2. **Can a small number of user-domain intraoral images improve model performance under annotation scarcity?** Adding 6 verified user-collected images was demonstrated to substantially improve Mask2Former Dice (0.356 → 0.767) and tooth separation capability.

3. **Can instance segmentation anchors be used to resolve the boundary ambiguity of semantic segmentation for adjacent teeth?** The proposed Boundary-Aware Instance Fusion was observed to successfully separate incisors in 3/4 validation cases while maintaining Dice comparable to semantic-only approaches.

4. **Does detection failure propagate to measurement failure?** The final protected evaluation demonstrated that YOLO11 domain shift (0/4 detections) caused the pipeline to fall back to full-image segmentation, resulting in inconsistent gap predictions — demonstrating end-to-end error propagation.

---

## 4. Novelty Framing

The novelty of this work is framed as follows:

> This work proposed a multi-model integration pipeline for automated intraoral diastema gap measurement, combining a lightweight object detector (YOLO11), a CNN semantic segmenter (U-Net++), a transformer semantic segmenter (SegFormer), and an instance segmenter (Mask2Former) through a boundary-aware distance-transform fusion strategy. The proposed fusion strategy was demonstrated to preserve instance-level tooth separation from Mask2Former while utilising the superior boundary coverage of semantic segmenters. Five geometric gap measurement methods were implemented and compared. The system was evaluated on a small protected clinical test set, revealing a domain-shift limitation in the detection stage and the absence of physical pixel-to-mm calibration as open challenges.

---

## 5. Language Guide

The following language is used consistently throughout this work:

| Acceptable | Avoided |
|-----------|---------|
| "proposed" | "clinically proven" |
| "investigated" | "state-of-the-art" |
| "demonstrated" | "guaranteed" |
| "observed" | "highly accurate" |
| "suggested" | "definitively shows" |
| "prototype" | "clinical system" |
| "evaluated on N=4 cases" | "validated clinically" |
| "under limited annotated data" | "fully generalised" |
| "a limitation of this work" | (omitted) |

---

## 6. What Is NOT Novel

The following are explicitly NOT claimed as novel contributions of this work:

- The U-Net++ architecture (Zhou et al., 2018)
- The SegFormer architecture (Xie et al., 2021)
- The Mask2Former architecture (Cheng et al., 2022)
- The YOLO11 / YOLOv architecture family (Ultralytics)
- The distance transform for spatial assignment
- The Dice + BCE loss function
- The five geometric gap measurement strategies individually

---

## 7. Summary

This project proposed and experimentally investigated a system for automated intraoral diastema gap analysis that:

1. Combines complementary segmentation model types (CNN semantic, transformer semantic, instance) through a boundary-aware fusion mechanism
2. Operates under severe annotation scarcity using pseudo-labels and limited user-verified data
3. Explicitly evaluates end-to-end error propagation from detection to gap measurement
4. Follows rigorous data separation with a frozen protected clinical test set
5. Honestly reports both successful and unsuccessful experimental outcomes

The system is described as a **research prototype**. Future work should address the identified domain-shift limitation, the calibration absence, and the need for a larger annotated clinical dataset.
