# Master Experiment Summary

**Project:** Automated Diastema Gap Detection and Measurement from Intraoral Images
**Status:** All technical experiments COMPLETE. Pipeline FROZEN.
**Final Proposed Method:** Boundary-Aware Instance Fusion

---

## Experiment Timeline and Summary Table

| Exp | Name | Dataset | Model / Method | Main Purpose | Key Result |
|-----|------|---------|----------------|--------------|------------|
| 1 | U-Net++ Baseline | 31 samples (8 verified + 23 pseudo-labels) | U-Net++ (ResNet-18 encoder) | Establish CNN semantic segmentation baseline | Dice 0.7553, IoU 0.6081; teeth merged in all 4 val cases (0/4 separated) |
| 2 | SegFormer Baseline | 31 samples (8 verified + 23 pseudo-labels) | SegFormer-b0 (mit-b0 encoder) | Establish transformer semantic segmentation baseline | Dice 0.7412, IoU 0.5919; 2.3x faster than U-Net++ but 0/4 teeth separated |
| 2B | U-Net++ vs SegFormer Disagreement | 4 verified val cases | U-Net++ vs SegFormer mask comparison | Quantify inter-model disagreement; justify fusion | 27% mean disagreement (IoU 0.7329); 1–4 px gap measurement divergence |
| 3 | Mask2Former Baseline | 31 samples (8 verified + 23 pseudo-labels) | Mask2Former (Swin-Tiny) | Instance segmentation for tooth separation | Dice 0.3563 (poor overlap), but 3/4 teeth separated; instance queries work |
| 3B | Mask2Former Instance Audit | 4 verified val cases | Mask2Former post-processing analysis | Diagnose why D_box=0 despite successful separation | Found pipeline re-merge bug: combined mask destroyed instance identity |
| 4 | Multi-Model Fusion (Baseline dataset) | 4 verified val cases | Equal-weight, confidence-weighted, boundary-aware | Evaluate 3 fusion strategies on baseline models | Boundary-aware: Dice 0.7551, 3/4 sep; Equal-weight: best Dice 0.7660 |
| 5 | YOLO11 Detection Baseline | 40 images (2 annotated, 38 background) | YOLO11n | Tooth region proposal for pipeline ROI | mAP50=0.0002, Recall=0.3333; severely underpopulated dataset |
| RT-DETR | Detection Comparison (Dataset v2) | 56 frontal images (38 pos, 18 bg) | YOLO11n vs RT-DETR-L | Corrected dataset, compare detectors | YOLO11: Recall 0.7143, mAP50=0.0101; RT-DETR: 0.0000 all metrics (capacity-data mismatch) |
| 6A | User-Collected Image Audit | 7 user-collected images | Pre-trained models (inference only) | Assess inference quality on real collected images | Models generalise partially; tooth regions identified but boundary precision lower |
| 6B | User-Collected Annotation Verification | 6 user images | Manual annotation verification | Verify 6 hand-annotated masks for training use | All 6 images passed Grade A quality; used in Experiment 7 |
| 7 | User-Domain Augmentation Ablation | Baseline 31 vs Augmented 37 (+ 6 user images) | U-Net++, SegFormer, Mask2Former (retrained) | Controlled ablation: does user-domain data help? | Mask2Former Dice: 0.3563 → 0.7669 (+115%); U-Net++ separation: 0/4 → 4/4 |
| 8 | Final Augmented Fusion Study | 4 verified val cases (augmented models) | All 6 fusion strategies on augmented checkpoints | Final fusion selection on best models | Boundary-aware: Dice 0.7568, Sep 3/4, Gap error 19.55 px; SELECTED as final method |
| 9 | Final Frozen Protected Clinical Eval | 4 protected clinical cases (never used in training) | Frozen Boundary-Aware Instance Fusion pipeline | Final evaluation on held-out real clinical images | YOLO11: 0/4 detected (domain shift); all 4 segmentation+fusion succeeded; no px→mm calibration available |

---

## Notes on Negative Results (Preserved Honestly)

- **YOLO11 baseline (Exp 5):** Near-zero metrics due to annotation scarcity (2 positive samples of 40). Result retained; shows the danger of severely imbalanced detection datasets.
- **RT-DETR:** Complete failure (0.0000 all metrics). Included as evidence of transformer-model data scarcity failure.
- **SegFormer separation rate:** 0/4 throughout all experiments; semantic blending prevents gap isolation. Reported without modification.
- **Experiment 9 YOLO11:** 0 detections on all 4 protected cases. Domain shift from training to clinical images. Not hidden.
- **Pixel-to-mm calibration:** No independent physical calibration exists in any image. mm error values are NOT reported.
