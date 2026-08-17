# Diastema Spacing Measurement Method Comparison

This document describes the 5 geometric measurement algorithms implemented in the quantification engine and compares their theoretical features.

---

## 1. Algorithm Overview

The engine compares five different algorithms to quantify the spacing between central incisors:

| Algorithm | Method Description | Primary Advantages | Limitations |
| :--- | :--- | :--- | :--- |
| **1. Bounding-Box Gap** | Horizontal subtraction of bounding box coordinates: $x_{\text{right\_min}} - x_{\text{left\_max}}$. | Extremely fast, simple. | Vulnerable to tooth rotation, tilt, and vertical overlap. |
| **2. Minimum Boundary Distance** | Pairwise Euclidean distance matrix between left and right contours: $\min \| p_L - p_R \|_2$. | Accurate for contact-point diastema. | Can underestimate average gap size if boundaries are noisy. |
| **3. Perpendicular Distance** | Estimates local boundary surface normal tangents to find orthogonal gap width. | Orthodontically correct; measures width perpendicular to tooth surface. | Highly dependent on smooth boundary segment estimation. |
| **4. Robust Median Distance** | Samples multi-point horizontal lines and computes the median with IQR outlier rejection. | Resilient to local contour noise, segmentation spikes, and outliers. | Less sensitive to local micro-variations. |
| **5. Proposed Adaptive Distance** | Fuses Minimum, Perpendicular, and Median methods based on tilt angle and contour curvature confidence. | Adapts to rotated, tipped, or irregularly shaped incisors. | Higher computational complexity. |

---

## 2. Evaluation Reference Table

The 4 ground-truth clinical measurement cases will serve as the final evaluation target:

| Case ID | Image File | Ground-Truth Diastema (mm) | Target Reference Pixel Gap (Approx. at 0.05 mm/px) |
| :---: | :---: | :---: | :---: |
| **Case 01** | `case_01_3mm.jpg` | **3.0 mm** | 60 pixels |
| **Case 02** | `case_02_1mm.jpg` | **1.0 mm** | 20 pixels |
| **Case 03** | `case_03_2mm.jpg` | **2.0 mm** | 40 pixels |
| **Case 04** | `case_04_2_5mm.jpg` | **2.5 mm** | 50 pixels |

---

## 3. Physical Calibration Strategy

Pixel distances ($d_{px}$) are converted to physical millimeters ($d_{mm}$) using:
$$d_{mm} = d_{px} \times s$$
where $s$ is the pixel scale factor ($\text{mm}/\text{pixel}$). 

For the prototype:
* Scale factor is calibrated using reference tooth anatomical width (average central incisor width = 8.5 mm).
* Clinical severity is classified into **Closed / No Diastema** ($<0.5$ mm), **Mild** ($0.5-1.5$ mm), **Moderate** ($1.5-2.5$ mm), and **Severe** ($>2.5$ mm).
* *Experimental results must be reported honestly with errors, and no premature clinical accuracy should be claimed.*
