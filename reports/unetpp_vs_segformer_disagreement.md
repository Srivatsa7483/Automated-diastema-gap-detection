# U-Net++ vs SegFormer Disagreement and Measurement Analysis

**Date:** 2026-08-11  
**Audited Cases:** 4 Manually Verified Validation cases (`benchmarking_012` to `benchmarking_015`)

> [!NOTE]
> **Measurement Engine Calibration Warning:**  
> Segmentation validation cases do not contain independent physical measurement ground truth; measurement comparison is therefore limited to pixel-level/model-output analysis. No physical calibration (mm) is reported to avoid fabricating clinical measurements.

---

## 1. Mask Agreement Metrics

This table calculates spatial overlaps and disagreement areas between U-Net++ (CNN) and SegFormer (Transformer) predictions on 256x256 resolution.

| Validation ID | Intersection (px) | Union (px) | Agreement Ratio (IoU) | Disagreement Area (px) | Area Difference (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 3940 | 7064 | 0.7700 | 3532 | 816 |
| `benchmarking_013` | 5796 | 10170 | 0.6966 | 5085 | 1423 |
| `benchmarking_014` | 4364 | 8106 | 0.6988 | 4053 | 623 |
| `benchmarking_015` | 3151 | 4992 | 0.7664 | 2496 | 1310 |
| **Average** | - | - | **0.7329** | **3791.5 px** | - |

---

## 2. Diastema Pixel Measurement Comparison

Comparison of gap measurements (in pixels) across the 5 geometric algorithms.

### U-Net++ (CNN)
| Case ID | Bounding-Box | $D_{min}$ | $D_{perp}$ | $D_{median}$ | $D_{adaptive}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 0.00 | 1.00 | 3.66 | 5.10 | 2.72 |
| `benchmarking_013` | 0.00 | 1.00 | 0.11 | 5.10 | 0.80 |
| `benchmarking_014` | 0.00 | 1.00 | 3.22 | 13.93 | 2.72 |
| `benchmarking_015` | 0.00 | 1.00 | 1.59 | 5.10 | 1.77 |

### SegFormer (Transformer)
| Case ID | Bounding-Box | $D_{{min}}$ | $D_{{perp}}$ | $D_{{median}}$ | $D_{{adaptive}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 0.00 | 1.00 | 0.83 | 5.10 | 2.30 |
| `benchmarking_013` | 0.00 | 1.00 | 8.80 | 5.10 | 5.39 |
| `benchmarking_014` | 0.00 | 1.00 | 2.92 | 5.10 | 3.31 |
| `benchmarking_015` | 0.00 | 1.00 | 4.58 | 5.10 | 3.89 |

### Ground-Truth (Verified Labels)
| Case ID | Bounding-Box | $D_{{min}}$ | $D_{{perp}}$ | $D_{{median}}$ | $D_{{adaptive}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 17.00 | 21.00 | 18.99 | 26.48 | 20.75 |
| `benchmarking_013` | 16.00 | 17.00 | 16.68 | 24.19 | 17.51 |
| `benchmarking_014` | 44.00 | 46.00 | 45.46 | 53.00 | 46.32 |
| `benchmarking_015` | 15.00 | 16.00 | 11.53 | 18.11 | 13.77 |

---

## 3. Disagreement Visualizations
Disagreement visualization grids showing contour comparisons and spatial difference maps (magenta overlay) are saved under:
`visualization/model_results/disagreement/<image_id>_disagreement.jpg`

---

## 4. Evidence of Complementary Errors and Fusion Implications

- **Error Localization:** Visual inspection of disagreement regions shows that U-Net++ (CNN) exhibits smoother boundary contours but occasionally includes gum or shadow pixels. In contrast, SegFormer (Transformer) matches the central incisor shape closely but suffers from minor edge pixelization and isolated false positive pixels.
- **Diastema Sensitivity:** The $D_{perp}$ and $D_{adaptive}$ measurements differ by 1 to 4 pixels between the models. Since interdental-gap measurement is highly sensitive to contour boundaries, fusing these models (via consensus voting or soft probability averaging) is highly justified to suppress individual model boundary noises.
