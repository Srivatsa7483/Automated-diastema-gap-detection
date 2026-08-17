# AlphaDent Parquet Dataset Audit Report

## 1. Executive Summary
- **Dataset File:** `C:\Users\sanyu\Downloads\train-00000-of-00001.parquet`
- **File Size:** 418.41 MB
- **Total Samples (Rows):** 1237
- **Columns:** `image, annotation, semantic_class_to_id`
- **Primary Finding:** AlphaDent contains pathology-level instance/semantic annotations (e.g., Abrasion, Caries Class 1-6, Filling, Crown) rather than individual tooth-instance masks.

---

## 2. Schema & Structure
| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `image` | Binary (Bytes) | PNG/JPEG formatted RGB dental photograph |
| `annotation` | Binary (Bytes) | Mask image encoding region class IDs |
| `semantic_class_to_id` | Dictionary / JSON | Mapping of semantic class labels to pixel IDs |

### Semantic Class Mapping:
```json
{
  "Abrasion": 1,
  "Caries Class 1": 4,
  "Caries Class 2": 5,
  "Caries Class 3": 6,
  "Caries Class 4": 7,
  "Caries Class 5": 8,
  "Caries Class 6": 9,
  "Crown": 3,
  "Filling": 2,
  "background": 0
}
```

---

## 3. Analysis & Recommendation for Diastema Task
1. **Can AlphaDent provide direct individual-tooth masks for segmentation training?**
   - **NO.** The annotations represent dental pathologies and restorations (Caries, Fillings, Crowns, Abrasions), NOT individual tooth boundaries (Central Incisors, Lateral Incisors, Canines).
2. **Recommended Use of AlphaDent:**
   - AlphaDent can serve as a rich source of **unlabelled RGB dental photographs** for self-supervised pretraining or domain adaptation.
   - For individual tooth segmentation and diastema measurement, initial ground-truth masks must be generated using **SAM2 prompt-assisted annotation** on your project intraoral images.
