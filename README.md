# Automated Diastema Gap Detection and Measurement

> **Research Prototype — Not Clinically Validated**
>
> This system is a research prototype developed as part of an academic investigation. It has not been validated in a clinical setting and must not be used as a diagnostic or measurement tool.

---

## 1. Project Objective

This project investigates automated detection, segmentation, and pixel-level measurement of the interdental gap (diastema) between the upper central incisors from frontal intraoral RGB photographs.

The core research questions are:
1. Can a multi-model segmentation ensemble reliably separate adjacent teeth for gap quantification?
2. Does a boundary-aware instance fusion strategy improve tooth separation under limited annotation?
3. How does detection failure propagate to downstream gap measurement error?

---

## 2. Final Proposed Method: Boundary-Aware Instance Fusion

```
Input: Frontal Intraoral RGB Photograph
              |
              v
   [1] Preprocessing
       - Bilateral denoising (edge-preserving)
       - CLAHE contrast enhancement (LAB channel)
       - Resize to 256 x 256 px
              |
              v
   [2] YOLO11 Region Proposal
       - Localise central incisor region
       - Fallback: whole image if no detection
              |
       ┌──────┴──────────────────────┐
       v                             v
   [3a] U-Net++                 [3b] SegFormer
   Semantic segmentation         Semantic segmentation
   (Dice 0.7535)                 (Dice 0.7371)
       │                             │
       └────────────┬────────────────┘
                    │
               [3c] Mask2Former
               Instance segmentation
               (Dice 0.7669)
                    │
                    v
   [4] Boundary-Aware Instance Fusion
       - Semantic ensemble: 0.5 * UNet + 0.5 * SegFormer
       - Instance anchors: Mask2Former L2 distance transform
       - Pixel assignment: nearest Mask2Former instance
                    |
                    v
   [5] Left / Right Incisor Mask Extraction
                    |
                    v
   [6] Geometric Gap Measurement Engine
       D_box | D_min | D_perp | D_median | D_adaptive
                    |
                    v
   Output: Predicted gap in pixels + 8-panel visualisation
```

**Selected in:** Experiment 8 (Boundary-Aware Instance Fusion)
**Selection basis:** Multi-objective analysis (Dice, Separation Rate, Gap Error)
**Validation Dice:** 0.7568 | **Separation Rate:** 3/4 (75%) | **D_adaptive MAE:** 19.55 px

---

## 3. Dataset Organization

```
data/
├── annotations/
│   ├── verified_pseudo_labels/     # 12 manually-verified benchmarking masks
│   └── user_verified/              # 6 user-collected Grade A masks (Exp 7+)
├── datasets/
│   ├── benchmarking/               # AlphaDent frontal subset (40 images)
│   │   └── frontal/
│   └── user_collected/             # 7 user images (6 used for training)
└── protected_cases/                # 4 clinical GT cases — EVALUATION ONLY
    ├── case_01_3mm.jpg
    ├── case_02_1mm.jpg
    ├── case_03_2mm.jpg
    └── case_04_2_5mm.jpg

models/
├── checkpoints/
│   ├── experiment_7/               # FROZEN — final training checkpoints
│   │   ├── unetplusplus/best_model.pth
│   │   ├── segformer/best_model.pth
│   │   └── mask2former/best_model.pth
│   └── yolo11/best.pt              # FROZEN — detection checkpoint
└── fusion/

visualization/
├── model_results/                  # Per-experiment comparison grids
└── final_protected_test/           # Experiment 9 outputs (4 cases × 8 files each)

reports/                            # All experiment reports (see below)
```

---

## 4. Dataset Statistics

| Component | Images | Annotation Type | Quality | Split |
|-----------|--------|-----------------|---------|-------|
| Benchmarking frontal (train) | 35 | Auto pseudo-labels (GrabCut) | A/B | Train |
| User-collected (verified) | 6 | Manual annotation | Grade A | Train (Exp 7+) |
| Benchmarking (validation) | 4 | Manual verification | Grade A | Validation |
| Protected clinical | 4 | GT mm measurements | Clinical | Test ONLY |
| Detection positives | 38 | YOLO bounding boxes | Verified | Detection train |
| Detection background | 18 | — | — | Detection train |

**Total training (segmentation):** 37 image-mask pairs (augmented configuration)
**Validation:** 4 cases
**Protected test:** 4 cases (never used in any training or model selection step)

---

## 5. Model List

| Model | Task | Architecture | Checkpoint |
|-------|------|-------------|------------|
| U-Net++ | Semantic segmentation | ResNet-18 encoder | experiment_7/unetplusplus/best_model.pth |
| SegFormer-b0 | Semantic segmentation | MiT-b0 encoder | experiment_7/segformer/best_model.pth |
| Mask2Former | Instance segmentation | Swin-Tiny | experiment_7/mask2former/best_model.pth |
| YOLO11n | Tooth region detection | YOLOv11 CSP | yolo11/best.pt |

---

## 6. Experiments

| Exp | Name | Key Finding |
|-----|------|-------------|
| 1 | U-Net++ Baseline | Dice 0.7553; 0/4 teeth separated |
| 2 | SegFormer Baseline | Dice 0.7412; 0/4 teeth separated; 2.3× faster |
| 2B | Disagreement Analysis | 27% inter-model disagreement; motivates fusion |
| 3 | Mask2Former Baseline | Dice 0.3563; 3/4 separated (instance queries work) |
| 3B | M2F Instance Audit | Found pipeline re-merge bug; diagnosed 0px D_box |
| 4 | Multi-Model Fusion | Boundary-aware: Dice 0.7551, 3/4 sep |
| 5 | YOLO11 Baseline | mAP50=0.0002 — annotation scarcity failure |
| RT-DETR | Detection Comparison | YOLO11 Recall=0.71 (v2); RT-DETR 0.00 (capacity mismatch) |
| 6A | User Image Audit | Inference on user images; partial generalisation |
| 6B | Annotation Verification | 6/6 Grade A verified for training |
| 7 | User-Domain Ablation | Mask2Former Dice: 0.36→0.77; U-Net++ sep: 0→4/4 |
| 8 | Final Fusion Study | Boundary-aware fusion SELECTED (multi-objective) |
| 9 | **Protected Clinical Eval** | YOLO: 0/4 detected; fusion succeeds; no px→mm calib |

---

## 7. Final Proposed Method

**BOUNDARY-AWARE INSTANCE FUSION**

Selected in Experiment 8 based on multi-objective validation analysis:
- Dice: 0.7568 (validation)
- Separation rate: 75% (3/4)
- D_adaptive MAE: 19.55 px

The method uses semantic predictions (U-Net++ + SegFormer ensemble) for detailed tooth coverage and Mask2Former instance anchors for spatial separation constraints via L2 distance transform.

---

## 8. Training Procedure

### Segmentation Models

```bash
# U-Net++
python train_unetplusplus.py

# SegFormer
python train_segformer.py

# Mask2Former
python train_mask2former.py
```

**Configuration (frozen):**
- Image size: 256×256
- Batch: 4 (2 for Mask2Former)
- Epochs: 15 (U-Net++, SegFormer), 5 (Mask2Former)
- Optimizer: Adam (U-Net++), AdamW (SegFormer, Mask2Former)
- Loss: Dice + BCE (U-Net++, SegFormer), M2F multi-task (Mask2Former)
- Seed: 42

### Detection Model

```bash
python train_yolo11.py
```

- Architecture: YOLO11n
- Epochs: 15, Batch: 2, Input: 256×256

---

## 9. Evaluation Procedure

### Validation Set (Experiments 1–8)

```bash
python run_final_fusion_study.py
```

Evaluates all 6 fusion strategies on the 4 verified validation cases.

### Final Protected Test (Experiment 9)

```bash
python experiment_9_protected_eval.py
```

Runs the FROZEN pipeline on 4 protected clinical cases. DO NOT retrain before this.

---

## 10. Results

### Segmentation (Augmented models, Validation set)

| Model | Dice | IoU | Teeth Separated |
|-------|------|-----|-----------------|
| U-Net++ | 0.7535 | 0.6050 | 4/4 |
| SegFormer | 0.7371 | 0.5890 | 0/4 |
| Mask2Former | 0.7669 | 0.6293 | 4/4 |
| **Boundary-Aware Fusion** | **0.7568** | **0.6123** | **3/4** |

### Final Protected Clinical Test (Experiment 9)

| Case | GT (mm) | YOLO | Separated | D_adaptive (px) |
|------|---------|------|-----------|----------------|
| case_01_3mm | 3.0 | FAILED | YES | 41.77 |
| case_02_1mm | 1.0 | FAILED | YES | 0.85 |
| case_03_2mm | 2.0 | FAILED | YES | 13.98 |
| case_04_2_5mm | 2.5 | FAILED | YES | 2.40 |

> **YOLO11 detected 0/4 cases.** Fallback (whole-image ROI) applied.
> **No pixel-to-mm calibration.** Physical mm error cannot be reported.

---

## 11. Limitations

1. **YOLO11 domain shift:** 0/4 detections on protected clinical cases
2. **No physical calibration:** Pixel-to-mm conversion not possible
3. **Small dataset:** N=4 validation and N=4 test cases; no statistical significance
4. **SegFormer tooth separation:** 0/4 across all experiments
5. **CPU-only:** ~1487 ms full pipeline latency
6. **Pseudo-label dependency:** 23/37 training samples are auto-generated

---

## 12. Reproducibility Instructions

1. **Clone repository** and install dependencies: `pip install -r requirements.txt`
2. **Data:** Place benchmarking images in `data/datasets/benchmarking/frontal/`, user images in `data/datasets/user_collected/`
3. **Pseudo-labels:** Run `python generate_pseudo_labels.py` (or use existing masks)
4. **Train segmenters (augmented):** Run `train_unetplusplus.py`, `train_segformer.py`, `train_mask2former.py`
5. **Train detection:** Run `train_yolo11.py`
6. **Validate:** Run `python run_final_fusion_study.py`
7. **Protected test:** Place clinical cases in `data/protected_cases/`, run `python experiment_9_protected_eval.py`

**Frozen checkpoints are available at:** `models/checkpoints/experiment_7/` and `models/checkpoints/yolo11/`

> Do not retrain or modify checkpoints to reproduce Experiment 9 results.

---

## 13. Protected-Test Methodology

The four clinical cases were **completely isolated** from the research process:

- **Never used for:** model training, validation, model selection, fusion selection, parameter tuning, threshold selection, or calibration
- **First and only use:** Experiment 9 (final frozen evaluation)
- **SHA-256 verification:** Pre- and post-run hashes of all 9 artefacts verified UNCHANGED
- **FREEZE rule:** All model parameters, thresholds, and measurement methods frozen before test began

---

## 14. Known Failure Cases

| Failure | Observed In |
|---------|-------------|
| YOLO11 0 detections | Experiment 9 (all 4 protected cases) |
| SegFormer 0 tooth separation | All experiments |
| Mask2Former Dice 0.35 (no domain data) | Experiment 3 (baseline only) |
| D_box = 0 (overlapping boxes) | Multiple experiments |
| No px→mm calibration | Experiment 9 |

---

## 15. Report Index

| Report | Description |
|--------|-------------|
| `reports/master_experiment_summary.md` | Summary table of all 13 experiments |
| `reports/final_model_comparison.md` | All metrics across all models |
| `reports/data_ablation_analysis.md` | Exp 7 ablation analysis |
| `reports/final_failure_analysis.md` | Classified failure analysis |
| `reports/research_contribution.md` | Research contributions |
| `reports/novelty_statement.md` | Academic novelty framing |
| `reports/final_architecture.md` | Architecture documentation |
| `reports/thesis_tables.md` | Thesis-ready tables |
| `reports/thesis_figures.md` | Figure index with captions |
| `reports/final_project_status.md` | Project status by category |
| `reports/experiment_9_final_protected_test.md` | Protected test report |
| `reports/final_data_integrity_audit.md` | SHA-256 integrity audit |

---

*This is a **research prototype**. It is not a medical device and must not be used for clinical diagnosis or treatment planning.*
