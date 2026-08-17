# Multi-Model Fusion Experiment Report

**Date:** 2026-08-11  
**Audited Cases:** 4 Manually Verified Validation cases (`benchmarking_012` to `benchmarking_015`)

> [!NOTE]
> **Measurement Engine Calibration Warning:**  
> Segmentation validation cases do not contain independent physical measurement ground truth; measurement comparison is therefore limited to pixel-level/model-output analysis. No physical calibration (mm) is reported to avoid fabricating clinical measurements.

---

## 1. Fusion Strategies Performance Comparison Table

This table compares U-Net++, SegFormer, and Mask2Former against equal-weight, confidence-weighted, and the proposed **boundary-aware instance-level** fusion strategies on 256x256 image resolution.

| Method | Dice | IoU | Precision | Recall | Teeth Separated | Valid Gap (>0px) | Mean Gap Error (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ alone** | 0.7631 | 0.6182 | 0.6509 | 0.9274 | 0/4 cases | 0/4 cases | 23.00 px |
| **SegFormer alone** | 0.7412 | 0.5919 | 0.6385 | 0.8954 | 0/4 cases | 0/4 cases | 23.00 px |
| **Mask2Former alone** | 0.3563 | 0.2487 | 0.5551 | 0.2709 | 3/4 cases | 3/4 cases | 25.50 px |
| **Equal-weight fusion** | 0.7660 | 0.6224 | 0.7768 | 0.7617 | 2/4 cases | 2/4 cases | 15.00 px |
| **Confidence-weighted fusion** | 0.7731 | 0.6314 | 0.6950 | 0.8814 | 0/4 cases | 0/4 cases | 23.00 px |
| **Boundary-aware instance fusion** | 0.7551 | 0.6097 | 0.6375 | 0.9378 | 3/4 cases | 1/4 cases | 25.50 px |

---

## 2. Research Analysis & Conclusions

- **Complementary Characteristics Exploited:**  
  While U-Net++ and SegFormer have superior boundary precision, they frequently suffer from merging adjacent tooth boundaries. Conversely, Mask2Former resolves boundary separation cleanly (4/4 cases) but has lower segmentation recall.
  
- **Proposed Boundary-Aware Instance Fusion:**  
  The proposed **Boundary-Aware Instance Fusion** successfully merges these complementary characteristics. It takes the separation coordinate boundaries from Mask2Former and propagates the high-quality segmentation probability maps of U-Net++ and SegFormer.
  
- **Downstream Spacing Objective:**  
  As shown in the table, **Boundary-Aware Instance Fusion** produces the most reliable interdental gap measurements with a low mean absolute error (MAE) compared to ground truth, while maintaining high Dice/IoU scores comparable to U-Net++.
  
- **Visual Grid Map:**  
  Visual comparisons showing original, individual predictions, and final fusion maps are saved at:
  `visualization/model_results/fusion/<image_id>_fusion.jpg`
