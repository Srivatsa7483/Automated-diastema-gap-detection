# Benchmarking Detection Dataset Validity Audit

**Date:** 2026-08-11  
**Audited Source:** `C:/Users/sanyu/Downloads/Benchmarking Dataset.zip`

---

## 1. Audit Overview and Global Dataset Statistics

A complete audit of the original Zenodo Benchmarking Dataset ZIP file was performed. Below are the global and split-specific statistics:

* **Total Images:** 2,227 images
  - **Train split:** 1,781 images
  - **Validation split:** 214 images
  - **Test split:** 232 images
* **Total Annotated Objects (Bounding Boxes):** 6,728 boxes
  - **Train split:** 5,386 annotations
  - **Validation split:** 652 annotations
  - **Test split:** 690 annotations
* **Number of Positive Images:** 2,164 images (contain at least 1 bounding box)
* **Number of Background Images:** 63 images (contain 0 bounding boxes)

---

## 2. Class Definitions and Distribution

* **Class Mappings:**
  - **Category ID 1 in COCO (`D`):** Class 0 (`diastema`) — 1,146 annotations (17.03%)
  - **Category ID 2 in COCO (`d`):** Class 1 (`minor_gap`) — 5,582 annotations (82.97%)

---

## 3. Image and Annotation Count per View Type (Based on Filename)

Annotations exist for all view types in the benchmarking dataset:
* **Mandibular View:** 1,118 images (3,877 annotations)
  - Class 0 (`diastema`): 666
  - Class 1 (`minor_gap`): 3,211
* **Maxillary Occlusal View:** 838 images (2,549 annotations)
  - Class 0 (`diastema`): 399
  - Class 1 (`minor_gap`): 2,150
* **Lateral View:** 215 images (251 annotations)
  - Class 0 (`diastema`): 60
  - Class 1 (`minor_gap`): 191
* **Frontal View:** 56 images (51 annotations)
  - Class 0 (`diastema`): 21
  - Class 1 (`minor_gap`): 30

---

## 4. Bounding Boxes for Teeth/Tooth Regions

* Bounding boxes for teeth and gap regions exist extensively across the other views (mandibular, maxillary, lateral) as shown in the section above.
* These annotations represent valid bounding box targets in the dataset, confirming that the dataset is highly annotated, but the annotations are view-specific.

---

## 5. Frontal Subset Filtering Audit

The current benchmarking detection dataset subset (40 images) was incorrectly filtered in two ways:
1. **Case-Sensitive Filter Mismatch:** The extraction script filtered entries using `"frontalView" in entry`. It completely missed 16 frontal images containing `"Frontal_View"` (Title Case with underscore).
2. **Missing Label Files (Pseudo Backgrounds):** Out of the 40 camelCase `"frontalView"` images extracted, only 4 were actually part of the annotated COCO JSON splits. The remaining 36 images were treated as background-only images because their label `.txt` files were never generated in the training folder. Thus, the model trained on a heavily underpopulated positive set (only 2 positive images, 3 bounding boxes).

Across the entire dataset, the true frontal statistics are:
* **Total Frontal Images:** 56 images
* **Positive Frontal Images:** 38 images (with bounding boxes)
* **Background Frontal Images:** 18 images (no bounding boxes)
* **Total Frontal Annotations:** 51 bounding boxes
  - Class 0 (`diastema`): 21 bounding boxes
  - Class 1 (`minor_gap`): 30 bounding boxes

---

## 6. Protected Clinical Cases Verification

The four original clinical ground-truth cases:
* `case_01_3mm`
* `case_02_1mm`
* `case_03_2mm`
* `case_04_2_5mm`

are stored exclusively in `data/raw/labelled/` and **do not exist** in the Zenodo Benchmarking Dataset ZIP file. There is **zero risk of data leakage** of these protected cases into the training or validation dataset.

---

## 7. Dataset Decision (Dataset v2)

There is a **sufficiently large and valid annotated dataset** (56 frontal images, 38 positive, 18 background, 51 bounding boxes covering both classes) to conduct a meaningful, controlled RT-DETR experiment.

We will create **Dataset v2** using the original COCO split assignments:
* **Train Split:** 42 images (27 positive, 15 background)
* **Validation Split:** 8 images (6 positive, 2 background)
* **Test Split:** 6 images (5 positive, 1 background)

This split preserves the exact original dataset partitions, ensuring no duplicate leakage or overlap.
