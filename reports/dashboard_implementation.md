# Interactive Research Dashboard Implementation

This document describes the design, setup, launch procedure, and calibration guidelines for the **Automated Diastema Quantification & Research Dashboard**.

---

## 1. System Overview

The dashboard is built using **Streamlit** to provide a presentation-ready interface for demonstrating the multi-model tooth segmentation and interdental gap measurement pipeline. It exposes all stages of the frozen research pipeline and displays the quantitative comparisons, fusion analyses, and critical failure findings from Experiments 1–9.

### Key Components Visualized
1. **Edge-Preserving Preprocessing:** Bilateral denoising and LAB CLAHE enhancement.
2. **YOLO11 region proposal:** Automatic incisor bounding box detection.
3. **Multi-branch segmentation:** Parallel inference from U-Net++, SegFormer, and Mask2Former.
4. **Boundary-Aware Instance Fusion:** Voronoi-like L2 distance transform spatial pixel assignment.
5. **Adaptive Measurement Engine:** Calculation of D_box, D_min, D_perp, D_median, and D_adaptive.
6. **Calibration Module:** Pixel-space or manual reference calibration (mm/px scale).
7. **Severity Assessment:** Configurable orthodontic severity classification.

---

## 2. Dependencies and Setup

Ensure that all required dependencies are installed in your Python environment:

```bash
pip install -r requirements.txt
```

### Key Libraries Utilized
- `streamlit>=1.30.0` (dashboard UI and state caching)
- `torch>=2.0.0` (deep learning backend)
- `opencv-python>=4.8.0` (image processing and visualization drawing)
- `segmentation-models-pytorch` (U-Net++ architecture loading)
- `transformers` (SegFormer and Mask2Former Hugging Face tokenizers/models)
- `ultralytics` (YOLO11 inference backend)
- `pandas`, `numpy`, `pillow` (data structures and image routing)

---

## 3. How to Launch the Dashboard

Run the following command from the project root directory:

```bash
streamlit run app/dashboard.py
```

Streamlit will automatically host the application locally (typically at `http://localhost:8501`) and open it in your default web browser.

---

## 4. Dashboard Page Structure

The application is organized into seven tabs, mapping directly to project requirements:

### Tab 1 — Overview
- Project introduction, problem statement, and proposed objectives.
- High-level architecture flowchart showing stages from image to assessment.
- Summary of core research contributions.

### Tab 2 — Live Analysis (Main Demo)
- Dropdown selector for 11 demo images (6 user-collected images, 4 validation cases, and 1 clinical case).
- Upload file area for custom user images.
- Interactive calibration inputs (known mm and measured pixels) to set the physical scale.
- Configurable severity sliders for Mild, Moderate, and Severe thresholds.
- **Visual Output Grid:** Displays original, preprocessed, YOLO11, U-Net++, SegFormer, Mask2Former, Boundary-Aware Fusion, and final measurement overlays in a grid layout.
- **Diastema Assessment Card:** Displays tooth detection status, separation success, individual pixel distances, and calibrated physical millimetre estimates with corresponding severity badges.

### Tab 3 — Model Comparison
- Renders tables containing the quantitative benchmarks for segmentation (U-Net++, SegFormer, Mask2Former) and detection (YOLO11, RT-DETR) from reports.
- Explains the RT-DETR model collapse under severe data scarcity (transformer capacity mismatch).

### Tab 4 — Fusion Analysis
- Compares U-Net++, SegFormer, and Mask2Former against Equal-weight, Confidence-weighted, and Boundary-aware instance fusion.
- Explains why standard semantic models blend adjacent tooth borders, why simple probability fusion bridges the gap, and why boundary-aware instance fusion is required.

### Tab 5 — Gap Measurement
- Outlines the definitions, mathematical formulations, and limitations of all 5 distance algorithms (D_box, D_min, D_perp, D_median, D_adaptive).
- Features a visual ASCII diagram illustrating boundary endpoints.

### Tab 6 — Final Evaluation
- Summarizes the findings of **Experiment 9: Frozen Protected Clinical Evaluation**.
- Documents the YOLO11 domain-shift failure (0/4 detections) and whole-image ROI fallback transparently.
- Lists the actual pixel measurements for all 4 protected cases.

### Tab 7 — Research / Limitations
- Discusses the core constraints: limited sample size (N=4), pseudo-label boundary noise, and lack of physical calibration objects.
- States clearly that the system is a **research prototype** and has **no clinical validation**.

---

## 5. Calibration Procedure

Intraoral photographs lack controlled working distances or standardized camera sensors. Therefore, nominal DPI metadata is non-defensible for mm measurements. To perform physical calibration in the dashboard:

1. **Upload / Select image** containing a visible reference object of known size (e.g. calibration probe, orthodontic band, or standard incisor width = 8.5 mm).
2. Measure the object width in pixel units (e.g. using an external editor or visual estimate).
3. Under **Calibration Mode**, select **Reference-object Calibration**.
4. Enter the **Known Ref Length (mm)** and the **Measured Ref Length (pixels)**.
5. The engine will calculate the scale factor:
   $$\text{mm/px} = \frac{\text{Known Length (mm)}}{\text{Measured Length (pixels)}}$$
6. All distance measurements will be multiplied by this scale factor and displayed under **Calibrated Prototype Estimate**.

---

## 6. Known Failures Handled in Code

- **YOLO11 Crop Failure:** If YOLO11 detects 0 bounding boxes (such as on protected clinical cases), the dashboard prints a warning warning banner and falls back to whole-image ROI processing rather than crashing.
- **Mask2Former Instance Failure:** If Mask2Former returns 0 instance predictions, the dashboard prints an error card warning that instance separation is unavailable, preventing the fabrication of measurements.
