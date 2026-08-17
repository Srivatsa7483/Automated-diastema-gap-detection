# Benchmarking Dataset Audit Report

**Generated:** 2026-08-11  
**Auditor:** Automated pipeline (inspection scripts)  
**Source:** `Benchmarking Dataset.zip` (1,496.8 MB) — `C:\Users\sanyu\Downloads\`

---

## 1. Dataset Overview

| Property | Value |
|---|---|
| ZIP file size | 1,496.8 MB |
| Total entries in ZIP | 12,969 |
| Total non-directory files | 12,950 |
| Total images (JPG) | 6,266 |
| COCO JSON annotation files | 2,230 |
| Label text files | 2,227 |
| XML annotation files | 2,227 |

---

## 2. Image View Type Distribution

| View Type | Count (in ZIP) |
|---|---|
| `frontalView` | 207 |
| `leftLateralView` | 194 |
| `rightLateralView` | 218 |
| `mandibularView` | 535 |
| `maxillaryView` | 416 |

> **Selected for project:** Frontal-view images only, as they best represent anterior diastema regions visible to the camera from a natural angle.

---

## 3. COCO Annotation Structure

**Inspected file:** `Benchmarking Dataset/test/test.json`

| Property | Value |
|---|---|
| Total images in COCO JSON | 232 |
| Total annotations | 690 |
| Annotation type | Bounding box (`bbox`) only — NO segmentation masks |
| COCO iscrowd | `"0"` (string, not int — mild format non-compliance) |

### Category IDs

| category_id | name | Count |
|---|---|---|
| 1 | `D` | 641 |
| 2 | `d` | 49 |

> **Interpretation:** Category names `D` and `d` most likely represent **diastema presence** (`D` = primary/visible diastema gap, `d` = smaller/secondary gap). This is a **diastema detection** dataset with bounding box labels, **NOT individual tooth segmentation masks**.

---

## 4. What the Benchmarking Dataset Can and Cannot Provide

### ✅ CAN be used for:
- Training/validating a tooth gap **detection** model (bounding box level)
- Providing context images for pseudo-labelling with SAM2
- Augmenting the unlabelled frontal image pool for self-supervised pretraining
- Qualitative visual inspection of frontal diastema cases

### ❌ CANNOT be used for:
- Individual tooth **segmentation** training (no polygon/mask annotations)
- Direct ground-truth mm gap measurements (no ruler/calibration markers documented)
- Replacing the 4 project-specific supervised measurement cases

---

## 5. Extraction Decision

**Extracted:** 40 frontal-view images selected from `test/images/` split.  
**Destination:** `data/raw/unlabelled/benchmarking_dataset/frontal/`  
**Selection method:** First 40 by filename sort from 156 available frontal-view JPGs.

| Sample filenames extracted |
|---|
| `anonymous-frontalView-1726740222877.jpg` |
| `anonymous-frontalView-1726841636858.jpg` |
| `anonymous-frontalView-1726896086667.jpg` |
| `anonymous-frontalView-1727270503644.jpg` |
| ... (40 total) |

---

## 6. Annotation Usability Assessment

| Annotation Type | Usable for Diastema Project? | Notes |
|---|---|---|
| Bounding boxes (`D`, `d`) | ✅ Partial — for detection training only | Cannot produce pixel-level masks |
| Segmentation masks | ❌ Not present | Not in this dataset |
| mm measurements | ❌ Not present | No calibration data |
| View classification | ✅ Yes — filename-encoded | `frontalView`, `mandibularView` etc. |

---

## 7. Risk and Constraint Notes

> [!WARNING]
> Do NOT treat these annotations as individual tooth segmentation masks. The `D`/`d` bounding boxes mark **gap regions**, not tooth instances.

> [!CAUTION]
> Do NOT fabricate pixel-to-mm calibration factors from this dataset. No scale markers are visible or documented in the metadata.

> [!NOTE]
> The 4 ground-truth measurement cases (measurements.csv) remain the only source of validated diastema mm values. Results from the benchmarking dataset must be reported as **prototype-level** only.

---

## 8. Next Steps

- [x] ZIP inspected and annotated structure documented
- [x] 40 frontal images extracted to `data/raw/unlabelled/benchmarking_dataset/frontal/`
- [x] `data/metadata/dataset_manifest.csv` created (44 rows: 4 GT + 40 unlabelled)
- [ ] Preprocess extracted images through `preprocessing/preprocess.py`
- [ ] Run SAM2 prompt-assisted annotation on unlabelled images (pseudo-labels only)
- [ ] Train detection ensemble (YOLO11 + RT-DETR) on bounding box annotations
- [ ] Train segmentation ensemble (Mask2Former + SegFormer) on SAM2-generated pseudo-masks
- [ ] Evaluate all 4 measurement methods against ground-truth cases
