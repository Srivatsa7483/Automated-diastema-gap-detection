# Dataset Roles and Conceptual Divisions

This document defines the roles of all images and annotations in the repository. Conceptual separation prevents data leakage and ensures clean model pretraining, validation, and testing.

---

## 1. conceptual Separation of Data

To ensure high research integrity and prevent premature generalization claims, the dataset is strictly partitioned into five distinct categories:

### 1. Ground Truth (Protected Evaluation Set)
* **Description:** Manually annotated tooth boundary masks and actual clinical mm measurements.
* **Preservation Rule:** **Protected.** Never modified or combined with training datasets. Only used as the final validation set for measurement methods and physical scale evaluation.
* **Contents (4 Cases):**
  - `case_01_3mm` (3.0 mm)
  - `case_02_1mm` (1.0 mm)
  - `case_03_2mm` (2.0 mm)
  - `case_04_2_5mm` (2.5 mm)
* **Tooth Masks:** 8 manually verified, high-quality masks under `data/annotations/segmentation/`.

### 2. Verified Additional Annotations (Fine-Tuning Set)
* **Description:** A representative subset of 12 unlabelled frontal images from the benchmarking dataset, with masks manually verified and corrected using the Streamlit dashboard.
* **Contents (12 Cases):**
  - `benchmarking_002` through `benchmarking_003`, `benchmarking_005` to `007`, and `benchmarking_009` to `015`.
* **Path:** `data/annotations/verified_pseudo_labels/`.
* **Role:** Primary source for fine-tuning segmentation models (U-Net++, SegFormer, Mask2Former).

### 3. Pseudo-Labeled Dataset (Pretraining Set)
* **Description:** Remaining 23 acceptable auto-generated incisor tooth masks (Class A and B) from the Benchmarking Dataset.
* **Contents (23 Cases):**
  - Remaining Class A/B benchmarking cases. Excludes Poor (C) and Invalid (D) cases to avoid introducing boundary noise.
* **Path:** `data/annotations/pseudo_labels/`.
* **Role:** Pretraining segmentation models before fine-tuning on the manually verified subset.

### 4. Unlabelled Dataset (Excluded)
* **Description:** Raw images that failed the pseudo-label quality check (Class C and D) due to bad illumination, severe tooth rotation, or incomplete incisor visibility.
* **Contents (5 Cases):**
  - `benchmarking_001`, `benchmarking_004`, `benchmarking_016`, `benchmarking_020`, `benchmarking_031`.
* **Role:** Excluded from segmentation training.

### 5. Diastema Detection Annotations (Detection Training Set)
* **Description:** Bounding box annotations from the Zenodo Benchmarking Dataset.
* **Contents:** YOLO format labels representing diastema presence (Categories `D` and `d`).
* **Path:** `data/annotations/detection/yolo_format/`.
* **Role:** Used exclusively for training and evaluating the YOLO11 and RT-DETR tooth gap detectors.

---

## 2. Data Flow Map

```mermaid
graph TD
    ZenodoZIP[Benchmarking Dataset.zip] -->|Extract 40 Frontal| RawUnlabelled[data/raw/unlabelled/]
    RawUnlabelled -->|Convert Bboxes| YOLOFormat[data/annotations/detection/yolo_format/]
    RawUnlabelled -->|Fast GrabCut| PseudoLabels[data/annotations/pseudo_labels/]
    
    PseudoLabels -->|Quality Audit| AuditReport{Audit Class A/B?}
    AuditReport -->|No: Class C/D| UnlabelledExclude[Unlabelled Dataset - Excluded]
    AuditReport -->|Yes: 23 Cases| PretrainSet[Pseudo-Labeled Pretraining Set]
    AuditReport -->|Selected 12 Cases| VerifiedSubset[Verified Additional Fine-Tuning Set]
    
    GTLabelled[data/raw/labelled/] -->|Manual Annotation| GTProtected[Ground Truth Protected Set]
```
