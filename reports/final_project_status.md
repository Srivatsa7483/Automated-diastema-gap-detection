# Final Project Status

**Date:** 2026-08-12
**Pipeline:** Boundary-Aware Instance Fusion — FROZEN
**Status:** All technical experimentation complete.

---

## Status Summary

| Category | Item | Status | Notes |
|----------|------|--------|-------|
| **DATASET** | Benchmarking frontal dataset (AlphaDent) | COMPLETE | 40 frontal images processed |
| **DATASET** | Pseudo-label generation | COMPLETE | 40 cases; 31 Grade A, 4 Grade B used |
| **DATASET** | Pseudo-label quality audit | COMPLETE | Grade C/D excluded |
| **DATASET** | Validation set manual verification | COMPLETE | 4 cases (benchmarking_012–015) |
| **DATASET** | User-collected image collection | COMPLETE | 7 images collected |
| **DATASET** | User-collected annotation verification | COMPLETE | 6 Grade A verified images |
| **DATASET** | Detection dataset (v2) | COMPLETE | 56 images (38 pos, 18 bg) |
| **DATASET** | Protected clinical cases | COMPLETE | 4 cases, never touched until Exp 9 |
| **DATASET** | Physical px→mm calibration | NOT AVAILABLE | No scale markers in any image |
| **MODEL EXPERIMENTATION** | U-Net++ baseline training | COMPLETE | Dice 0.7553 (baseline), 0.7535 (aug) |
| **MODEL EXPERIMENTATION** | SegFormer baseline training | COMPLETE | Dice 0.7412 (baseline), 0.7371 (aug) |
| **MODEL EXPERIMENTATION** | Mask2Former baseline training | COMPLETE | Dice 0.3563 (baseline), 0.7669 (aug) |
| **MODEL EXPERIMENTATION** | YOLO11 detection (v1) | COMPLETE | mAP50=0.0002 (imbalanced data) |
| **MODEL EXPERIMENTATION** | YOLO11 detection (v2) | COMPLETE | mAP50=0.0101, Recall=0.7143 |
| **MODEL EXPERIMENTATION** | RT-DETR detection (v2) | COMPLETE | All metrics 0.0000 (data scarcity) |
| **MODEL EXPERIMENTATION** | User-domain augmentation retraining (Exp 7) | COMPLETE | All 3 segmenters retrained |
| **FUSION** | Equal-weight fusion | COMPLETE | Dice 0.7992 (best Dice), 3/4 sep |
| **FUSION** | Confidence-weighted fusion | COMPLETE | Dice 0.7789, 0/4 sep |
| **FUSION** | Boundary-Aware Instance Fusion | COMPLETE | Dice 0.7568, 3/4 sep — SELECTED |
| **FUSION** | Final fusion comparison (Exp 8) | COMPLETE | All 6 methods compared |
| **FUSION** | Method selection | COMPLETE | Boundary-Aware Instance Fusion selected |
| **MEASUREMENT** | D_box implementation | COMPLETE | Frozen |
| **MEASUREMENT** | D_min implementation | COMPLETE | Frozen |
| **MEASUREMENT** | D_perp implementation | COMPLETE | Frozen |
| **MEASUREMENT** | D_median implementation | COMPLETE | Frozen |
| **MEASUREMENT** | D_adaptive implementation | COMPLETE | Frozen |
| **MEASUREMENT** | Physical mm calibration | NOT AVAILABLE | No defensible calibration exists |
| **FINAL EVALUATION** | Protected test execution (Exp 9) | COMPLETE | 4 cases, frozen pipeline |
| **FINAL EVALUATION** | YOLO11 on protected cases | COMPLETE (FAILED) | 0/4 detected; fallback used |
| **FINAL EVALUATION** | Segmentation on protected cases | COMPLETE | All 4 cases processed |
| **FINAL EVALUATION** | Fusion on protected cases | COMPLETE | All 4 separated naturally |
| **FINAL EVALUATION** | Pixel gap measurements | COMPLETE | All 5 methods, all 4 cases |
| **FINAL EVALUATION** | Physical mm error | NOT AVAILABLE | No independent calibration |
| **FINAL EVALUATION** | Data integrity audit | COMPLETE | All 9 SHA-256 hashes verified unchanged |
| **LIMITATIONS** | Domain shift documented | COMPLETE | See final_failure_analysis.md |
| **LIMITATIONS** | Calibration limitation documented | COMPLETE | See final_failure_analysis.md |
| **LIMITATIONS** | Sample size limitation documented | COMPLETE | See final_failure_analysis.md |
| **REPRODUCIBILITY** | All checkpoints saved | COMPLETE | models/checkpoints/experiment_7/ |
| **REPRODUCIBILITY** | Training scripts preserved | COMPLETE | train_*.py files in project root |
| **REPRODUCIBILITY** | Evaluation script | COMPLETE | experiment_9_protected_eval.py |
| **REPRODUCIBILITY** | Requirements documented | LIMITED | requirements.txt exists (partial) |
| **REPRODUCIBILITY** | GPU training verified | NOT AVAILABLE | CPU-only environment |

---

## Final Research Documents

| Document | Path | Status |
|----------|------|--------|
| Master experiment summary | `reports/master_experiment_summary.md` | COMPLETE |
| Final model comparison | `reports/final_model_comparison.md` | COMPLETE |
| Failure analysis | `reports/final_failure_analysis.md` | COMPLETE |
| Research contribution | `reports/research_contribution.md` | COMPLETE |
| Novelty statement | `reports/novelty_statement.md` | COMPLETE |
| Architecture document | `reports/final_architecture.md` | COMPLETE |
| Thesis tables | `reports/thesis_tables.md` | COMPLETE |
| Thesis figure index | `reports/thesis_figures.md` | COMPLETE |
| Project status (this file) | `reports/final_project_status.md` | COMPLETE |
| Protected test report | `reports/experiment_9_final_protected_test.md` | COMPLETE |
| Data integrity audit | `reports/final_data_integrity_audit.md` | COMPLETE |
| README | `README.md` | UPDATED |

---

## Final Conclusion

> The project successfully developed and experimentally evaluated a multi-model intraoral tooth segmentation and interdental gap analysis prototype across nine experiments. The experiments demonstrated the complementary behaviour of semantic (U-Net++, SegFormer) and instance (Mask2Former) segmentation models and investigated a boundary-aware fusion strategy under limited annotated data. User-domain augmentation with six verified images produced substantial improvements, most notably in Mask2Former Dice (+115%) and tooth separation capability.
>
> However, the final protected clinical evaluation (Experiment 9) revealed a substantial domain-shift limitation in YOLO11 detection (0/4 detections on protected cases) and the absence of independent physical pixel-to-mm calibration prevents valid clinical mm prediction for any of the four cases.
>
> Therefore, the current system is described as a **research prototype** and is **not a clinically validated diagnostic or measurement system**.

---

**PROJECT TECHNICAL EXPERIMENTATION COMPLETE — FINAL RESEARCH DOCUMENTATION READY**
