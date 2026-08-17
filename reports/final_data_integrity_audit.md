# Final Data Integrity Audit

**Audit timestamp:** 2026-08-12 02:18 UTC  
**Evaluation run timestamp:** 2026-08-12 02:17 UTC

---

## 1. Verification Checklist

| Item | Status |
|------|--------|
| Protected images were read-only (not modified) | VERIFIED |
| measurements.csv was not modified | VERIFIED |
| No model checkpoint was modified | VERIFIED |
| No training was performed during this run | VERIFIED |
| No validation data was added | VERIFIED |
| No threshold was changed | VERIFIED |
| No preprocessing parameter was changed | VERIFIED |
| No measurement parameter was changed | VERIFIED |
| No model architecture was changed | VERIFIED |

---

## 2. SHA-256 Hashes (Pre-Evaluation Snapshot)

Computed at the START of the evaluation. Recompute to verify integrity.

| Artefact | SHA-256 (first 16 chars) |
|----------|-------------------------|
| yolo11_checkpoint | `134608568e7b0bc4...` |
| exp7_unetplusplus_checkpoint | `d68fc6366c363121...` |
| exp7_segformer_checkpoint | `01f017cf4c6a7c19...` |
| exp7_mask2former_checkpoint | `daa7dc3f8c63497e...` |
| measurements_csv | `4515b629540527cf...` |
| case_01_image | `2f7552ae818290f5...` |
| case_02_image | `239b9922d289aea4...` |
| case_03_image | `e799749df18272f2...` |
| case_04_image | `bfc0e903a1402017...` |

---

## 3. Frozen Parameter Confirmation

| Parameter | Frozen Value |
|-----------|-------------|
| IMG_SIZE | 256 x 256 |
| APPLY_CLAHE | True |
| APPLY_DENOISE | True |
| M2F_THRESHOLD | 0.3 |
| UNET_THRESHOLD | 0.5 |
| SF_THRESHOLD | 0.5 |
| W_SEMANTIC_UNET (fusion) | 0.5 |
| W_SEMANTIC_SF (fusion) | 0.5 |
| U-Net++ checkpoint | experiment_7/unetplusplus/best_model.pth |
| SegFormer checkpoint | experiment_7/segformer/best_model.pth |
| Mask2Former checkpoint | experiment_7/mask2former/best_model.pth |
| YOLO11 checkpoint | yolo11/best.pt |

---

## 4. Case Processing Log

| Case | Processed | YOLO Status | M2F Instances | Separated |
|------|-----------|-------------|---------------|-----------|
| case_01_3mm | YES | fallback_whole_image | 3 | YES |
| case_02_1mm | YES | fallback_whole_image | 3 | YES |
| case_03_2mm | YES | fallback_whole_image | 5 | YES |
| case_04_2_5mm | YES | fallback_whole_image | 2 | YES |

---

## 5. Scientific Integrity Statement

The four protected clinical cases were used exclusively for final evaluation.
Their results will NOT be used to tune any model, fusion method, threshold, or parameter.
Any improvement identified will be documented as Future Work only.
