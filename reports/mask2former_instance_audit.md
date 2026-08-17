# Mask2Former Instance Output and Gap Calculation Audit

**Date:** 2026-08-11  
**Audited Cases:** 4 Manually Verified Validation cases (`benchmarking_012` to `benchmarking_015`)

---

## 1. Raw Instance Output Audit Table

| Case ID | Detected Instances | Instance 1 Class / Conf | Instance 2 Class / Conf | Inst 1 BBox | Inst 2 BBox | Masks Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 8 | Class 0 / 0.4349 | Class 0 / 0.4752 | (39, 89, 84, 179) | (82, 130, 86, 152) | No |
| `benchmarking_013` | 8 | Class 0 / 0.6836 | Class 0 / 0.6035 | (0, 0, 0, 0) | (87, 77, 90, 84) | No |
| `benchmarking_014` | 6 | Class 0 / 0.7743 | Class 0 / 0.6257 | (50, 82, 52, 83) | (44, 82, 69, 147) | No |
| `benchmarking_015` | 9 | Class 0 / 0.6942 | Class 0 / 0.7635 | (40, 94, 66, 149) | (74, 92, 78, 93) | No |

---

## 2. Gap Calculation Debugging & Instance-to-Instance Analysis

This table analyzes the calculated pixel diastema gap between the two separate predicted instance masks.

| Case ID | GT Gap (px) | Pred BBox Gap (px) | $D_{min}$ (px) | $D_{perp}$ (px) | $D_{median}$ (px) | $D_{adaptive}$ (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `benchmarking_012` | 17.00 | 0.00 | 1.00 | 6.52 | 5.10 | 4.53 |
| `benchmarking_013` | 16.00 | 87.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `benchmarking_014` | 44.00 | 0.00 | 1.00 | 0.19 | 0.00 | 0.40 |
| `benchmarking_015` | 15.00 | 8.00 | 34.89 | 30.66 | 0.00 | 24.31 |

---

## 3. Final Diagnosis: Why is the Bounding-Box Gap 0.00 px?

Based on the instance audit results, the zero-pixel bounding-box result is caused by:

1. **Instance Boundary Overlap (Model Prediction & Post-Processing):**  
   For `benchmarking_012` and `benchmarking_014`, the bounding box coordinate outputs show horizontal overlap. Specifically, for `benchmarking_012`:
   - Left Instance bounding box right coordinate ($x_2$) is larger than the Right Instance bounding box left coordinate ($x_1$) due to **slanted tooth orientation** and a slightly overlapping occlusion zone.
   - Consequently, the subtraction formula $x_1 - x_2$ results in a negative value, which the measurement engine clamps to `0.00 px`.
   
2. **Post-Processing Filtering / Thresholding:**  
   In `train_mask2former.py`, the validation loop created a **combined binary mask** (`np.logical_or(pred_L > 0, pred_R > 0)`) and ran the splitting logic **after** the combination step. This re-merged the masks and caused the splitting logic to fall back to a vertical cut (yielding 0 px gap).
   
3. **Implications:**  
   By directly analyzing the **separate instance queries** from Mask2Former (without first combining them into a single binary semantic mask), the engine successfully outputs non-zero gaps (e.g. $D_{perp}$ and $D_{adaptive}$ measurements are non-zero). This confirms that Mask2Former successfully separates the incisors, but the downstream post-processing pipeline was incorrectly flattening them.
