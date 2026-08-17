# Final Failure Analysis

**Scope:** Honest analysis of all observed failures across Experiments 1–9.
**Purpose:** This document does NOT hide failures. It classifies them by root cause.

---

## Failure Classification System

- **MODEL LIMITATION** — the model architecture or training procedure is inherently insufficient
- **DATA LIMITATION** — the available training or test data is insufficient or mismatched
- **PIPELINE LIMITATION** — a design or integration fault in the pipeline logic
- **CALIBRATION LIMITATION** — absence of physical calibration makes mm measurement impossible

---

## 1. YOLO11 Domain Shift (Experiment 9)

**Category:** DATA LIMITATION + MODEL LIMITATION

**Observation:** YOLO11 detected 0 bounding boxes across all four protected clinical test cases (case_01–04). The whole-image fallback was applied for all four cases.

**Root cause analysis:**
- The YOLO11 training dataset consisted of 38 frontal intraoral images from the benchmarking dataset (AlphaDent-style frontal photographs). The protected clinical cases were photographed under different clinical conditions — different zoom level, focal distance, background, and lighting than the benchmarking dataset.
- YOLO11n (2.6M parameters) is a lightweight model whose detection priors are strongly shaped by the distribution of training images. With only 38 positive training examples, the model's decision boundary is narrow. Significant appearance difference between training and test images causes confidence scores to drop below the detection threshold.
- This constitutes a **domain shift failure**: the model is not defective, but the training distribution does not cover the test distribution.

**Impact on pipeline:** Full-image ROI was used as fallback, meaning the segmentation models received the full uncropped image (900×604 to 848×510 px) rather than a tight incisor crop. This likely explains the inconsistency in predicted pixel gap values across the four cases.

**Classification:** DATA LIMITATION (insufficient training domain coverage) + MODEL LIMITATION (small model, narrow generalisation)

---

## 2. Imaging Protocol Mismatch Between Benchmarking and Clinical Images

**Category:** DATA LIMITATION

**Observation:** The benchmarking dataset (AlphaDent frontal subset) and the four protected clinical cases appear to differ in:
- Photographic zoom / working distance
- Dental arch framing (full arch vs. close-up incisor view)
- Ambient lighting and colour temperature
- Camera sensor and JPEG compression settings (case_01 has 240 DPI JFIF tag; others have aspect-ratio-only tags)

**Impact:** This mismatch propagates through the entire pipeline. YOLO11 fails to localise the region of interest. Segmentation models receive differently-composed images than what they were trained on.

**Classification:** DATA LIMITATION

---

## 3. Whole-Image ROI Fallback Effect

**Category:** PIPELINE LIMITATION

**Observation:** When YOLO11 returns 0 detections, the pipeline applies the whole image as the ROI. This is by design (documented in Experiment 9), but it introduces inconsistency:
- case_01 (900×604) produces D_adaptive = 41.77 px
- cases 02–04 (848×475 to 848×510) produce D_adaptive = 0.85–13.98 px

The very high value in case_01 and very low values in cases 02–04 are consistent with the segmentation models responding to very different image compositions when the ROI is the entire image rather than a tight incisor crop.

**Classification:** PIPELINE LIMITATION (fallback behaviour not equivalent to proper ROI localisation)

---

## 4. Pixel-to-Millimetre Calibration Limitation

**Category:** CALIBRATION LIMITATION

**Observation:** None of the four protected clinical images contain a visible physical scale marker, calibration reference, or known-dimension object. The JFIF DPI metadata present in case_01 (240 DPI) represents the camera sensor's nominal pixel density — not the actual physical imaging scale, which depends on focal distance and working distance in intraoral photography.

**Consequence:** Physical mm predictions cannot be computed without fabricating a calibration factor. Using the four known ground-truth mm values (3.0, 1.0, 2.0, 2.5 mm) to derive a conversion factor would constitute information leakage from the test set into the prediction, invalidating the evaluation.

**Consequence on error reporting:** The `Predicted mm`, `Absolute Error (mm)`, `MAE (mm)`, and `RMSE (mm)` columns are all N/A in the final protected test results. This is scientifically correct.

**Classification:** CALIBRATION LIMITATION

---

## 5. Small Sample Size Throughout

**Category:** DATA LIMITATION

**Observation:** All models were trained and validated on a very small dataset:
- Training set: 31 (baseline) or 37 (augmented) image-mask pairs
- Validation set: 4 manually verified cases
- Protected test set: 4 cases

With N=4 validation cases, no statistical significance can be claimed. Confidence intervals cannot be computed. The validation Dice scores (e.g., 0.7568) describe model performance on four specific images — not generalised performance.

**Classification:** DATA LIMITATION

---

## 6. Pseudo-Label Dependency

**Category:** DATA LIMITATION + MODEL LIMITATION

**Observation:** 23 of the 31 baseline training samples were automatically generated pseudo-labels produced by a GrabCut-based segmentation pipeline (not manual clinical annotation). Of 40 pseudo-label cases generated:
- 31 (77.5%) were Grade A
- 4 (10.0%) were Grade B
- 3 (7.5%) were Grade C (excluded)
- 2 (5.0%) were Grade D / invalid (excluded)

Grade C and D cases were excluded, but Grade B cases (minor boundary artefacts) remained in training. The models may have learned to reproduce pseudo-label boundary patterns rather than true anatomical tooth boundaries.

**Classification:** DATA LIMITATION (annotation quality) + MODEL LIMITATION (model learns from imperfect labels)

---

## 7. Limited Manually Verified Data (6 User Images)

**Category:** DATA LIMITATION

**Observation:** The user-domain augmentation study (Experiment 7) added only 6 manually verified images. While these produced a dramatic improvement for Mask2Former (+115% Dice), six images is insufficient to constitute a robust domain adaptation dataset. The improvement may reflect overfitting to the specific characteristics of those 6 images rather than genuine domain generalisation.

**Classification:** DATA LIMITATION

---

## 8. Computational Limitations

**Category:** MODEL LIMITATION + PIPELINE LIMITATION

**Observation:**
- All training and inference was performed on CPU.
- Mask2Former (47M params) required ~1001 ms per inference on CPU. The full pipeline (U-Net++ + SegFormer + Mask2Former + fusion) requires approximately 1487 ms on CPU.
- Training was limited to 5 epochs for Mask2Former and 15 epochs for U-Net++ and SegFormer due to time constraints.
- GPU training was not available, preventing larger batch sizes, more epochs, or data augmentation experiments.

**Classification:** MODEL LIMITATION (limited training capacity) + PIPELINE LIMITATION (high inference latency)

---

## 9. Mask2Former Training Limitations

**Category:** MODEL LIMITATION + DATA LIMITATION

**Observation:**
- Mask2Former (Swin-Tiny backbone, facebook/mask2former-swin-tiny-coco-instance) was pre-trained on MS-COCO instance segmentation. Intraoral tooth images are a significantly different domain.
- Only 5 epochs of fine-tuning were performed. The multi-task Mask2Former loss (classification + mask + dice loss) requires more iterations to converge from dental image data.
- On the baseline dataset (Exp 3), Mask2Former achieved Dice = 0.3563 — dramatically worse than U-Net++ and SegFormer. Adding 6 user images (Exp 7) brought Dice to 0.7669, suggesting the model is highly sensitive to domain-relevant training examples.
- In Experiment 3B, an instance post-processing bug was found: combining instance masks into a single binary mask before re-splitting destroyed instance identities and caused D_box = 0.

**Classification:** MODEL LIMITATION (domain gap, insufficient fine-tuning) + PIPELINE LIMITATION (post-processing bug in baseline Mask2Former pipeline, corrected for Experiments 7–9)

---

## 10. SegFormer Tooth Separation Failure

**Category:** MODEL LIMITATION

**Observation:** SegFormer-b0 achieved 0/4 tooth separation across all experiments (baseline and augmented). The transformer attention mechanism in SegFormer generates global context representations that are effective for overall mask shape but tend to blur inter-object boundaries. With adjacent teeth nearly touching, the segmentation probability field smoothly bridges the interdental gap, preventing connected-component separation.

This is consistent with SegFormer's known behaviour: it excels at scene-level semantic segmentation but lacks the object-level discrimination of instance segmentation architectures.

**Classification:** MODEL LIMITATION (architecture not suited for adjacent-object boundary separation without explicit instance queries)

---

## Summary Table

| Failure | Type | Severity | Affected Experiments |
|---------|------|----------|---------------------|
| YOLO11 domain shift (0/4 detections) | DATA + MODEL | High | Exp 9 |
| No px→mm calibration | CALIBRATION | High | Exp 9 |
| Small validation set (N=4) | DATA | High | Exp 1–9 |
| SegFormer 0/4 tooth separation | MODEL | Medium | Exp 2, 7, 8 |
| Pseudo-label boundary noise | DATA | Medium | Exp 1–4, 7–8 |
| Mask2Former fine-tuning (only 5 epochs) | MODEL | Medium | Exp 3 |
| Mask2Former instance post-processing bug | PIPELINE | Medium | Exp 3 (fixed in 7–9) |
| Whole-image ROI fallback effect | PIPELINE | Medium | Exp 9 |
| Protocol mismatch (benchmarking vs clinical) | DATA | Medium | Exp 9 |
| CPU-only training / inference | MODEL+PIPELINE | Low-Med | All |
| 6 user images only for domain augmentation | DATA | Low | Exp 7 |
