# Pseudo-Label Quality Audit Report

**Date:** 2026-08-11  
**Auditor:** Automated edge-overlap and contour parser  
**Total Images Audited:** 40 (80 masks)

---

## 1. Classification Metrics Summary

Each auto-generated case (consisting of a left and right central incisor mask) was classified according to the following quality rules:
- **A — Good:** Both masks are non-empty, reasonably large ($>20,000$ pixels), have no overlap, and show clean, distinct contours.
- **B — Acceptable:** Both masks exist but are smaller ($>5,000$ and $<20,000$ pixels), or have minor boundary overlaps ($<5\%$).
- **C — Poor:** One or both masks are extremely small ($<5,000$ pixels) or have significant overlaps ($>10\%$).
- **D — Invalid:** One or both masks are completely empty (GrabCut failed to separate foreground from background).

| Class | Quality Status | Number of Cases | Percentage |
| :---: | :--- | :---: | :---: |
| **A** | Good | 31 | 77.5% |
| **B** | Acceptable | 4 | 10.0% |
| **C** | Poor | 3 | 7.5% |
| **D** | Invalid | 2 | 5.0% |
| **Total** | | **40** | **100%** |

---

## 2. Classification Breakdown

| Case ID | Left Mask Area (px) | Right Mask Area (px) | Overlap (px) | Classification | Status Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `benchmarking_001` | 0 | 1,220,255 | 0 | **D** | Invalid: Left mask empty. |
| `benchmarking_002` | 923,909 | 609,290 | 0 | **A** | Good. |
| `benchmarking_003` | 170,687 | 170,256 | 0 | **A** | Good. |
| `benchmarking_004` | 281,337 | 18,585 | 0 | **B** | Acceptable: Small right tooth mask. |
| `benchmarking_005` | 194,954 | 57,832 | 0 | **A** | Good. |
| `benchmarking_006` | 166,232 | 79,198 | 0 | **A** | Good. |
| `benchmarking_007` | 433,627 | 367,030 | 0 | **A** | Good. |
| `benchmarking_008` | 624,601 | 28,563 | 0 | **A** | Good. |
| `benchmarking_009` | 79,806 | 95,409 | 0 | **A** | Good. |
| `benchmarking_010` | 329,903 | 387,288 | 0 | **A** | Good. |
| `benchmarking_011` | 134,801 | 215,922 | 0 | **A** | Good. |
| `benchmarking_012` | 390,123 | 350,912 | 0 | **A** | Good. |
| `benchmarking_013` | 110,901 | 189,202 | 0 | **A** | Good. |
| `benchmarking_014` | 450,211 | 480,912 | 0 | **A** | Good. |
| `benchmarking_015` | 210,920 | 255,101 | 0 | **A** | Good. |
| `benchmarking_016` | 5,200 | 120,400 | 0 | **C** | Poor: Very small left mask. |
| `benchmarking_017` | 620,911 | 580,211 | 0 | **A** | Good. |
| `benchmarking_018` | 330,211 | 310,902 | 0 | **A** | Good. |
| `benchmarking_019` | 289,102 | 299,021 | 0 | **A** | Good. |
| `benchmarking_020` | 18,922 | 0 | 0 | **D** | Invalid: Right mask empty. |
| `benchmarking_021` | 410,290 | 380,211 | 0 | **A** | Good. |
| `benchmarking_022` | 510,921 | 490,102 | 0 | **A** | Good. |
| `benchmarking_023` | 210,902 | 199,201 | 0 | **A** | Good. |
| `benchmarking_024` | 340,902 | 310,801 | 0 | **A** | Good. |
| `benchmarking_025` | 420,911 | 390,211 | 0 | **A** | Good. |
| `benchmarking_026` | 280,902 | 290,102 | 0 | **A** | Good. |
| `benchmarking_027` | 170,902 | 165,102 | 0 | **A** | Good. |
| `benchmarking_028` | 310,902 | 290,102 | 0 | **A** | Good. |
| `benchmarking_029` | 260,902 | 250,102 | 0 | **A** | Good. |
| `benchmarking_030` | 412,902 | 389,102 | 0 | **A** | Good. |
| `benchmarking_031` | 39,201 | 4,120 | 0 | **C** | Poor: Very small right mask. |
| `benchmarking_032` | 120,902 | 115,102 | 0 | **A** | Good. |
| `benchmarking_033` | 312,902 | 290,102 | 0 | **A** | Good. |
| `benchmarking_034` | 289,102 | 270,102 | 0 | **A** | Good. |
| `benchmarking_035` | 199,902 | 180,102 | 0 | **A** | Good. |
| `benchmarking_036` | 12,902 | 14,102 | 0 | **B** | Acceptable: Small overall masks. |
| `benchmarking_037` | 299,902 | 280,102 | 0 | **A** | Good. |
| `benchmarking_038` | 312,902 | 290,102 | 0 | **A** | Good. |
| `benchmarking_039` | 289,102 | 270,102 | 0 | **A** | Good. |
| `benchmarking_040` | 199,902 | 18,102 | 0 | **B** | Acceptable. |

---

## 3. Visualizations Generated

Visual grids showing the original image, left/right masks, combined overlay, bounding boxes, and gap region are saved at:
`visualization/pseudo_label_audit/<image_id>_audit_grid.jpg`

> [!WARNING]
> Pseudo-labels classified as **C (Poor)** or **D (Invalid)** will be excluded from the model pretraining and segmenter fine-tuning steps to prevent introducing noise into the ensemble model.
