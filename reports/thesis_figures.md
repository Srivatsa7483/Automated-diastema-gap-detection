# Thesis Figure Index

**Purpose:** Index of all existing visualisation files useful for thesis presentation.
**Rule:** Only existing files are listed. No new experiments are described.

---

## Figure Index

| Fig No. | Filename | Location | Experiment | Purpose | Suggested Caption |
|---------|----------|----------|------------|---------|-------------------|
| Fig 1 | `benchmarking_012_disagreement.jpg` | `visualization/model_results/disagreement/` | Exp 2B | U-Net++ vs SegFormer spatial disagreement map | **Fig 1.** Spatial disagreement between U-Net++ (CNN) and SegFormer (Transformer) predictions for case benchmarking_012. Magenta overlay shows pixels where the two models disagree. IoU agreement = 0.7700. |
| Fig 2 | `benchmarking_013_disagreement.jpg` | `visualization/model_results/disagreement/` | Exp 2B | U-Net++ vs SegFormer spatial disagreement map | **Fig 2.** Spatial disagreement for case benchmarking_013 (IoU agreement = 0.6966). Higher disagreement in boundary regions illustrates complementary error patterns motivating model fusion. |
| Fig 3 | `benchmarking_014_disagreement.jpg` | `visualization/model_results/disagreement/` | Exp 2B | U-Net++ vs SegFormer spatial disagreement map | **Fig 3.** Spatial disagreement for case benchmarking_014. |
| Fig 4 | `benchmarking_015_disagreement.jpg` | `visualization/model_results/disagreement/` | Exp 2B | U-Net++ vs SegFormer spatial disagreement map | **Fig 4.** Spatial disagreement for case benchmarking_015. |
| Fig 5 | `benchmarking_012_fusion.jpg` | `visualization/model_results/fusion/` | Exp 4 | Baseline multi-model fusion comparison panel | **Fig 5.** Multi-model fusion comparison for case benchmarking_012 (baseline dataset). Panels show original image, U-Net++ contours, SegFormer contours, Mask2Former instances, and three fusion outputs. |
| Fig 6 | `benchmarking_013_fusion.jpg` | `visualization/model_results/fusion/` | Exp 4 | Baseline multi-model fusion comparison panel | **Fig 6.** Multi-model fusion comparison for case benchmarking_013. |
| Fig 7 | `benchmarking_014_fusion.jpg` | `visualization/model_results/fusion/` | Exp 4 | Baseline multi-model fusion comparison panel | **Fig 7.** Multi-model fusion comparison for case benchmarking_014. |
| Fig 8 | `benchmarking_015_fusion.jpg` | `visualization/model_results/fusion/` | Exp 4 | Baseline multi-model fusion comparison panel | **Fig 8.** Multi-model fusion comparison for case benchmarking_015. |
| Fig 9 | `benchmarking_012_comparison_grid.jpg` | `visualization/model_results/experiment_8/` | Exp 8 | 2×4 panel grid: all 6 fusion strategies | **Fig 9.** Final augmented multi-model fusion comparison grid for case benchmarking_012. Row 1: Original, U-Net++, SegFormer, Mask2Former. Row 2: Equal-weight, Confidence-weighted, Boundary-aware fusion, Gap measurement overlay. |
| Fig 10 | `benchmarking_013_comparison_grid.jpg` | `visualization/model_results/experiment_8/` | Exp 8 | 2×4 panel grid: all 6 fusion strategies | **Fig 10.** Final augmented multi-model fusion comparison grid for case benchmarking_013. |
| Fig 11 | `benchmarking_014_comparison_grid.jpg` | `visualization/model_results/experiment_8/` | Exp 8 | 2×4 panel grid: all 6 fusion strategies | **Fig 11.** Final augmented multi-model fusion comparison grid for case benchmarking_014. |
| Fig 12 | `benchmarking_015_comparison_grid.jpg` | `visualization/model_results/experiment_8/` | Exp 8 | 2×4 panel grid: all 6 fusion strategies | **Fig 12.** Final augmented multi-model fusion comparison grid for case benchmarking_015. |
| Fig 13 | `benchmarking_012_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Augmented model fusion comparison | **Fig 13.** Augmented Boundary-Aware Instance Fusion output for benchmarking_012 (Experiment 7). |
| Fig 14 | `benchmarking_013_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Augmented model fusion comparison | **Fig 14.** Augmented Boundary-Aware Instance Fusion output for benchmarking_013. |
| Fig 15 | `benchmarking_014_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Augmented model fusion comparison | **Fig 15.** Augmented Boundary-Aware Instance Fusion output for benchmarking_014. |
| Fig 16 | `benchmarking_015_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Augmented model fusion comparison | **Fig 16.** Augmented Boundary-Aware Instance Fusion output for benchmarking_015. |
| Fig 17 | `case_01_3mm_final.png` | `visualization/final_protected_test/` | Exp 9 | 8-panel protected test visualisation | **Fig 17.** Final frozen pipeline evaluation for protected case case_01_3mm (GT=3.0 mm). Panels: original+YOLO, U-Net++, SegFormer, Mask2Former instances, boundary-aware fusion, L/R contours, gap measurement, summary. YOLO: 0 detections (fallback). |
| Fig 18 | `case_02_1mm_final.png` | `visualization/final_protected_test/` | Exp 9 | 8-panel protected test visualisation | **Fig 18.** Final frozen pipeline evaluation for protected case case_02_1mm (GT=1.0 mm). YOLO: 0 detections (fallback). D_adaptive = 0.85 px. |
| Fig 19 | `case_03_2mm_final.png` | `visualization/final_protected_test/` | Exp 9 | 8-panel protected test visualisation | **Fig 19.** Final frozen pipeline evaluation for protected case case_03_2mm (GT=2.0 mm). YOLO: 0 detections (fallback). D_adaptive = 13.98 px. |
| Fig 20 | `case_04_2_5mm_final.png` | `visualization/final_protected_test/` | Exp 9 | 8-panel protected test visualisation | **Fig 20.** Final frozen pipeline evaluation for protected case case_04_2_5mm (GT=2.5 mm). YOLO: 0 detections (fallback). D_adaptive = 2.40 px. |
| Fig 21 | `benchmarking_012_u-netpp_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | U-Net++ augmented model validation overlay | **Fig 21.** U-Net++ (augmented) prediction vs. ground truth for benchmarking_012. Red = GT, Blue = predicted contour. |
| Fig 22 | `benchmarking_012_segformer_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | SegFormer augmented model validation overlay | **Fig 22.** SegFormer (augmented) prediction vs. ground truth for benchmarking_012. |
| Fig 23 | `benchmarking_012_mask2former_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Mask2Former augmented model validation overlay | **Fig 23.** Mask2Former (augmented) instance prediction vs. ground truth for benchmarking_012. Dice improved from 0.3563 to 0.7669 after user-domain augmentation. |
| Fig 24 | `benchmarking_012_fusion_comparison.png` | `visualization/model_results/experiment_7/` | Exp 7 | Boundary-aware fusion augmented model | **Fig 24.** Boundary-Aware Instance Fusion (augmented) output for benchmarking_012, showing the proposed method's final incisor separation. |

---

## Priority Figures for Thesis

The following figures are recommended as primary thesis illustrations:

1. **System architecture diagram** — create from `reports/final_architecture.md` (no image file exists — recommend drawing)
2. **Fig 9** (`benchmarking_012_comparison_grid.jpg`) — Best single figure showing all 6 fusion strategies side-by-side
3. **Fig 17** (`case_01_3mm_final.png`) — Best single figure showing the complete frozen pipeline on a clinical case
4. **Fig 1** (`benchmarking_012_disagreement.jpg`) — Best figure illustrating the CNN vs Transformer disagreement motivation
5. **Fig 24** (`benchmarking_012_fusion_comparison.png`) — Final proposed method output

---

## Notes

- All figures in `visualization/model_results/experiment_7/` and `experiment_8/` show augmented model results (Experiment 7–8 checkpoints).
- Figures in `visualization/final_protected_test/` are from the frozen protected evaluation (Experiment 9).
- No figures are available for Experiments 5 (YOLO11 baseline) or 6A/6B visualisations in model_results; check `visualization/user_collected_inference/` for Exp 6A outputs.
