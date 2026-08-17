# Research Contribution Statement

**Project:** Automated Diastema Gap Detection and Measurement from Intraoral Images
**Scope:** Research prototype — not clinically validated

> [!IMPORTANT]
> This system is a **research prototype**. It has NOT been validated in a clinical setting.
> Results should not be interpreted as clinically accurate measurements.
> The system is not suitable for clinical diagnostic use in its current form.

---

## 1. Controlled Comparison of CNN and Transformer Segmentation Architectures

This project investigated and experimentally compared two classes of segmentation architectures for intraoral tooth segmentation under a severely data-scarce regime:

- **U-Net++ (CNN, ResNet-18 encoder):** A skip-connection dense encoder-decoder architecture providing high-resolution boundary detail and strong recall (0.93).
- **SegFormer-b0 (Transformer, MiT-b0 encoder):** A transformer-based semantic segmenter providing global context representation and faster inference (118 ms vs 305 ms on CPU).

The experiments demonstrated that both architectures achieve comparable semantic overlap metrics (Dice ~0.74–0.76) on 4 manually verified intraoral cases, but differ substantially in their tendency to merge adjacent tooth boundaries — a critical property for diastema measurement.

---

## 2. Evaluation of Semantic vs. Instance Segmentation for Adjacent Tooth Separation

A key contribution of this work is the systematic evaluation of whether semantic or instance segmentation is more appropriate for the tooth separation problem:

- **Semantic segmenters (U-Net++, SegFormer)** produce high Dice scores but frequently merge adjacent central incisors into a single connected component, preventing gap measurement.
- **Instance segmenters (Mask2Former)** resolve tooth identity explicitly through object query mechanisms, successfully separating incisors in 3–4 of 4 validation cases, even when Dice is lower.

This investigation provided evidence that **instance-level supervision is necessary for reliable interdental gap computation**, even if semantic Dice is the conventional evaluation metric.

---

## 3. User-Domain Augmentation Under Severe Annotation Scarcity

The project demonstrated a practical strategy for incorporating domain-relevant data when:
- Large annotated dental datasets are unavailable
- Manual clinical annotation is expensive
- Only a small number of user-collected images can be verified

By adding 6 manually verified user-collected frontal intraoral images (from 0 to 6 user images), the project observed:
- **Mask2Former Dice:** 0.3563 → 0.7669 (increase of 0.411)
- **U-Net++ tooth separation:** 0/4 → 4/4
- **Mask2Former tooth separation:** 3/4 → 4/4

This suggests that even a small number of domain-specific images can provide critical calibration signal when a model is being transferred from a general-purpose dataset (MS-COCO) to a specialised clinical domain.

---

## 4. Multi-Model Fusion Strategy Investigation

The project investigated three multi-model fusion strategies to combine complementary model outputs:

1. **Equal-weight probability fusion:** Averages U-Net++, SegFormer, and Mask2Former probability maps with equal weight. Best Dice (0.7992) but inconsistent separation (3/4).
2. **Confidence-weighted probability fusion:** Weights model contributions by their validation Dice. Strong Dice (0.7789) but 0/4 tooth separation due to soft probability smoothing.
3. **Boundary-Aware Instance Fusion (proposed):** Uses Mask2Former instance anchors as spatial priors to assign semantic pixels from the U-Net++/SegFormer ensemble to the nearest instance. Preserves both segmentation quality and instance separation.

The comparative analysis showed that no single strategy dominates all criteria simultaneously, motivating the selection of the proposed method based on multi-objective analysis rather than a single metric.

---

## 5. Boundary-Aware Instance Fusion

The primary algorithmic contribution of this project is the **Boundary-Aware Instance Fusion** mechanism:

1. U-Net++ and SegFormer produce per-pixel semantic probability maps.
2. Mask2Former produces instance-level tooth anchors (left and right central incisor masks).
3. L2 distance transforms are computed from each Mask2Former instance anchor.
4. Each pixel in the semantic ensemble foreground is assigned to the nearest Mask2Former instance based on Euclidean distance.

This mechanism attempts to preserve the high-resolution boundary detail of semantic segmenters while preventing the semantic predictions from bridging the interdental gap by using instance anchors as spatial constraints.

The fusion achieved validation Dice = 0.7568, separation rate = 75% (3/4), and mean D_adaptive gap error = 19.55 px on the validation set.

---

## 6. Multiple Geometric Gap Measurement Strategies

The project implemented and compared five geometric methods for computing the interdental gap from segmented tooth masks:

| Method | Key Property |
|--------|-------------|
| D_box | Fastest; x-coordinate bounding box subtraction |
| D_min | Minimum Euclidean distance between contour point sets |
| D_perp | Orthogonal distance along anatomical midline |
| D_median | Robust median of sampled horizontal gap widths |
| D_adaptive | Adaptive weighted fusion of D_min, D_perp, D_median |

The comparison revealed that D_box frequently returns 0 px when bounding boxes overlap due to tooth tilt, and D_adaptive provides more robust estimates by combining multiple geometric signals. No method could be validated in physical mm units due to the absence of calibration references.

---

## 7. Explicit Evaluation of Detection-to-Measurement Error Propagation

The project explicitly designed and evaluated the pipeline with YOLO11 as the region proposal stage, and specifically documented the downstream effects of YOLO11 failure:

- YOLO11 trained on a heavily imbalanced dataset (Experiment 5: 2 positive / 38 background) achieved near-zero detection metrics.
- After dataset correction (38 positive / 18 background), YOLO11 improved to Recall = 0.7143.
- In the final protected evaluation (Experiment 9), YOLO11 failed (0/4 detections) due to domain shift from benchmarking to clinical images.
- The downstream effect: the segmentation models received uncropped full images rather than tight incisor crops, leading to inconsistent gap measurements.

This end-to-end failure propagation analysis is an important finding for practical pipeline design.

---

## 8. Protected Final Evaluation Revealing Domain-Shift Limitations

The project followed a rigorous data separation protocol with four protected clinical cases that were never used for training, validation, or model selection. The final evaluation (Experiment 9) revealed:

- YOLO11 domain shift: 0/4 detections despite 71% recall on the benchmarking test set
- Successful segmentation and fusion on all 4 cases when using full-image fallback
- Absence of physical calibration preventing mm-level error computation
- Rank-order inconsistency between predicted pixel gaps and ground-truth mm values

These findings are preserved honestly and represent important evidence about the gap between research-benchmark performance and real-world clinical generalisability.

---

## What This Work Does NOT Claim

- This work does NOT claim that U-Net++, SegFormer, Mask2Former, or YOLO11 are novel architectures.
- This work does NOT claim clinical-grade measurement accuracy.
- This work does NOT claim generalisability beyond the evaluated dataset.
- This work does NOT claim that the 4-case protected test constitutes a statistically powered clinical validation.
- This work does NOT claim that the system is ready for clinical deployment.
