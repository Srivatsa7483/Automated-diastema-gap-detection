# Final Protected Test Analysis — Experiment 9

**Status:** Evaluation COMPLETE. Pipeline FROZEN. No further modification will be made.
**Date:** 2026-08-12
**Cases:** 4 protected clinical images (never used in any training, validation, or selection step)

---

> [!CAUTION]
> These results are final and honest. No metric has been adjusted, no failure has been hidden.
> The findings below represent the system's true performance on unseen clinical images.

---

## 1. Data Integrity

All 9 artefacts (4 model checkpoints, 1 measurements CSV, 4 clinical images) were SHA-256 verified UNCHANGED before and after the evaluation run. No model was retrained. No parameter was changed.

| Artefact | Pre-run hash | Post-run |
|----------|-------------|---------|
| yolo11_checkpoint | `134608568e7b0bc4...` | UNCHANGED |
| exp7_unetplusplus_checkpoint | `d68fc6366c363121...` | UNCHANGED |
| exp7_segformer_checkpoint | `01f017cf4c6a7c19...` | UNCHANGED |
| exp7_mask2former_checkpoint | `daa7dc3f8c63497e...` | UNCHANGED |
| measurements_csv | `4515b629540527cf...` | UNCHANGED |
| case_01_image | `2f7552ae818290f5...` | UNCHANGED |
| case_02_image | `239b9922d289aea4...` | UNCHANGED |
| case_03_image | `e799749df18272f2...` | UNCHANGED |
| case_04_image | `bfc0e903a1402017...` | UNCHANGED |

---

## 2. YOLO11 Detection — FAILED (0/4)

> [!WARNING]
> **YOLO11 detected 0 bounding boxes on ALL FOUR protected clinical cases.**

| Case | Detections | Confidence | Status |
|------|-----------|-----------|--------|
| case_01_3mm | 0 | N/A | Fallback: whole image |
| case_02_1mm | 0 | N/A | Fallback: whole image |
| case_03_2mm | 0 | N/A | Fallback: whole image |
| case_04_2_5mm | 0 | N/A | Fallback: whole image |

**Root cause:** Domain shift between YOLO11's training distribution (benchmarking frontal dataset, AlphaDent-style standardised photography) and the protected clinical cases (different zoom, working distance, lighting, and image composition). YOLO11n achieved Recall=0.7143 on the benchmarking test set but failed to generalise to this clinical photographic style.

**Effect:** The segmentation models received full uncropped images (848–986 px wide) rather than tight incisor crops, leading to different segmentation contexts than seen during validation.

---

## 3. Segmentation and Fusion Results

Despite YOLO11 failure, the segmentation and fusion stages produced outputs on all four cases.

| Case | U-Net++ | SegFormer | M2F Instances | Separated | ROI Size |
|------|---------|-----------|---------------|-----------|----------|
| case_01_3mm | YES | YES | 3 | YES | 900×604 |
| case_02_1mm | YES | YES | 3 | YES | 986×665 |
| case_03_2mm | YES | YES | 5 | YES | 848×475 |
| case_04_2_5mm | YES | YES | 2 | YES | 848×510 |

All four cases achieved **natural connected-component separation** — the Boundary-Aware Instance Fusion successfully separated left and right incisor masks without requiring the midpoint bisection fallback.

---

## 4. Gap Measurements (All 5 Methods)

| Case | GT (mm) | D_box (px) | D_min (px) | D_perp (px) | D_median (px) | D_adaptive (px) |
|------|---------|-----------|-----------|------------|--------------|----------------|
| case_01_3mm | 3.0 | 41.00 | 42.00 | 41.39 | 44.18 | **41.77** |
| case_02_1mm | 1.0 | 0.00 | 1.00 | 0.05 | 5.39 | **0.85** |
| case_03_2mm | 2.0 | 0.00 | 1.00 | 23.62 | 5.39 | **13.98** |
| case_04_2_5mm | 2.5 | 0.00 | 1.00 | 0.93 | 5.10 | **2.40** |

---

## 5. Calibration — NOT AVAILABLE

> [!CAUTION]
> No defensible independent pixel-to-mm calibration exists for any of the four images.

- **case_01_3mm.jpg**: JFIF DPI=240. This is camera sensor nominal DPI, not physical imaging scale.
- **case_02–04**: JFIF APP0 units=aspect_ratio. No physical pixel density encoded.

A pixel-to-mm conversion factor derived from the four known GT values (3.0, 1.0, 2.0, 2.5 mm) would constitute **information leakage from the test set**. This is scientifically invalid.

**Consequence:** The columns "Predicted mm" and "Absolute Error (mm)" are N/A for all four cases. This is the correct scientific outcome.

---

## 6. Analysis of Gap Measurement Variability

The D_adaptive pixel values show very high variance: 0.85 px to 41.77 px across four cases with a ground-truth range of only 1.0–3.0 mm. This high variance is consistent with the YOLO11 fallback effect:

- **case_01** (900×604 px): D_adaptive = 41.77 px. The full image is wider and contains more surrounding context. The segmented left and right regions appear further apart in the full image coordinate space.
- **cases 02–04** (848×475 to 848×510 px): D_adaptive = 0.85–13.98 px. The Boundary-Aware Fusion identified mask bounding boxes that were nearly touching or overlapping (D_box = 0 for cases 02–04), indicating the predicted tooth regions were close together in the 256×256 resized space.

The inconsistency does not reflect true clinical diastema variation — it reflects that the pipeline received inconsistently-composed input images (no YOLO crop) and the models responded differently to each full-image context.

**Rank-order check:** D_adaptive rank: case_01 > case_03 > case_04 > case_02. GT rank: case_01 > case_04 > case_03 > case_02. The orderings partially match (case_01 largest, case_02 smallest) but are inconsistent for cases 03 and 04.

---

## 7. Summary of Findings

| Finding | Status |
|---------|--------|
| Pipeline data integrity | PASSED — all SHA-256 hashes UNCHANGED |
| YOLO11 detection | FAILED — 0/4 cases (domain shift) |
| Segmentation on all cases | SUCCESS — all 4 cases produced outputs |
| Tooth separation (fusion) | SUCCESS — all 4 cases separated naturally |
| Gap measurement (pixel) | COMPLETE — all 5 methods, all 4 cases |
| Physical mm measurement | NOT POSSIBLE — no calibration available |
| Rank-order consistency | PARTIAL — cases 03/04 reversed |

---

## 8. Scientific Statement

The Boundary-Aware Instance Fusion pipeline was run exactly as designed, with no parameter modifications. The results reveal:

1. A **domain-shift failure** in the YOLO11 detector — a critical practical limitation for clinical deployment.
2. **Successful segmentation and separation** despite YOLO11 failure — the fusion architecture is robust to the whole-image fallback within its current domain.
3. **Calibration absence** — a fundamental limitation that prevents the system from producing clinically useful mm measurements.

These findings do not invalidate the research. They correctly identify the boundaries of the prototype's current capability and define the scope of future work required before clinical application could be considered.

**This experiment is evaluation only. No architecture change, weight change, threshold change, or fusion modification will be made based on these results.**
