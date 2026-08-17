# User-Collected Annotation Candidate Ranking

**Date:** 2026-08-11  
**Source Dataset:** 7 User-Collected Frontal Intraoral Images (`user_001.jpg` to `user_007.jpg`)

---

## 1. Ranking Summary

Each user-collected image was evaluated after running multi-model qualitative inference (YOLO11, U-Net++, SegFormer, Mask2Former, and Boundary-Aware Fusion). The suitability for manual annotation bootstrapping is classified into three tiers:

- **Class A (Excellent Candidate):** High quality, clear incisor/gap structures, and successful multi-model boundary-aware fusion left/right split.
- **Class B (Usable Candidate):** Clear structures, but fusion model failed to split the mask cleanly, requiring manual bbox initialization.
- **Class C (Poor Candidate):** Low sharpness, poor instance detection, or severe occlusion.

| Rank | Image ID | Filename | Sharpness | Brightness | Fusion Split | Class Tier | Annotation Action |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | `user_collected_007` | `user_007.jpg` | 22.08 | 57.41 | **Success (5.5k / 5.7k px)** | **Class A** | Bootstrap using fusion bounding boxes |
| **2** | `user_collected_004` | `user_004.jpg` | 32.17 | 62.07 | **Success (5.4k / 4.9k px)** | **Class A** | Bootstrap using fusion bounding boxes |
| **3** | `user_collected_005` | `user_005.jpg` | 123.89 | 84.44 | Partial (1.4k / 6.0k px) | **Class B** | Requires manual bbox adjustment |
| **4** | `user_collected_002` | `user_002.jpg` | 47.73 | 66.40 | Fail (0.0k / 8.2k px) | **Class B** | Requires manual bbox adjustment |
| **5** | `user_collected_006` | `user_006.jpg` | 45.78 | 74.13 | Fail (0.0k / 10.8k px) | **Class B** | Requires manual bbox adjustment |
| **6** | `user_collected_003` | `user_003.jpg` | 30.26 | 71.30 | Fail (0.0k / 7.0k px) | **Class B** | Requires manual bbox adjustment |
| **7** | `user_collected_001` | `user_001.jpg` | 29.96 | 64.87 | Fail (0.0k / 9.5k px) | **Class C** | Reject or fully manual annotation |

---

## 2. Detailed Candidate Analysis

### 2.1 Class A: Excellent Candidates (Bootstrappable)

* **`user_007.jpg` (Rank 1):**
  - **Metrics:** Sharpness: 22.08, Brightness: 57.41.
  - **Analysis:** Despite lower absolute sharpness, the semantic boundaries are highly distinct. The boundary-aware fusion succeeded in splitting the segmentation mask into a very balanced left incisor mask (5,568 px) and right incisor mask (5,748 px). Excellent visibility of the central interdental region.
  - **Recommendation:** Proceed with GrabCut/SAM2 pre-annotation proposal.

* **`user_004.jpg` (Rank 2):**
  - **Metrics:** Sharpness: 32.17, Brightness: 62.07.
  - **Analysis:** Both central incisors are clearly visible without occlusion. U-Net++ and SegFormer masks converged cleanly. Boundary-aware fusion successfully separated the left incisor (5,456 px) and right incisor (4,903 px).
  - **Recommendation:** Proceed with GrabCut/SAM2 pre-annotation proposal.

---

### 2.2 Class B: Usable Candidates (Requires Bounding Box Initialization)

* **`user_005.jpg` (Rank 3):**
  - **Metrics:** Sharpness: 123.89, Brightness: 84.44.
  - **Analysis:** Exhibits the highest sharpness and contrast in the dataset. Both central incisors and the gap are clearly defined. However, the fusion split was highly skewed (Left = 1,408 px, Right = 6,075 px) because Mask2Former instance centroids were offset.
  - **Recommendation:** Suitable for manual annotation, but pre-annotation proposal needs minor manual adjustments.

* **`user_002.jpg`, `user_006.jpg`, `user_003.jpg` (Ranks 4-6):**
  - **Analysis:** These images have clear tooth boundaries and good contrast. The semantic segmenters successfully mapped the incisors, but the boundary-aware fusion failed to divide the left and right incisors (assigning all area to one side). This was caused by Mask2Former failing to find separate anchors.
  - **Recommendation:** Usable for manual annotation, but requires the annotator to manually draw bounding boxes for each incisor rather than relying on automatic proposals.

---

### 2.3 Class C: Poor Candidates (Reject or Fully Manual)

* **`user_001.jpg` (Rank 7):**
  - **Analysis:** Shows low sharpness. Mask2Former failed to identify any instances (0 instances), and semantic segmentation masks had high edge disagreement. The interdental region is blurry and hard to distinguish.
  - **Recommendation:** Reject from high-priority annotation list to avoid introducing noisy labels.

---

## 3. Dataset Integration & Research Value

- **Category Separation:** These 7 images are designated as **USER_UNLABELLED**. They remain strictly separate from **GROUND_TRUTH** (clinical cases) and **MANUALLY_VERIFIED** (benchmarking dataset).
- **Domain Value:** These images represent an independent intraoral domain sample (collected externally). Once manually verified/annotated using SAM2, they can be utilized for domain robustness validation, external validation testing, and semi-supervised training.
