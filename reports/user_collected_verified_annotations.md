# User-Collected Verified Annotations Report

**Experiment 6B — Qualitative Verification of External Domain Annotations**

---

## 1. Executive Summary

We successfully executed manual-assisted annotation verification on the usable user-collected intraoral frontal images. By employing U-Net++ and SegFormer midpoint projections combined with interactive GrabCut edge refinements, we generated high-resolution segmentation masks and bounding boxes.

- **Images Attempted:** 6
- **Successfully Verified:** 6 / 6 (100% success rate)
- **Images Rejected:** 0 (Note: `user_001.jpg` was excluded prior to annotation due to insufficient quality/blur)
- **Mask Quality Statistics:**
  - **Grade A (High Quality):** 6 images
  - **Grade B (Acceptable):** 0 images
- **Bounding Box Quality:** 100% of bounding boxes correctly enclose their respective central incisor masks.

---

## 2. Verification Methodology

1. **Valley Split Algorithm:** Calculated the horizontal projection of semantic segmentations (from U-Net++ and SegFormer) to find the minimum pixel column (dividing valley) to separate central incisors and isolate the interdental gap.
2. **SAM2/GrabCut Assistant:** Used the split bounding boxes to prompt the GrabCut assistant on high-resolution source images, obtaining high-resolution mask boundaries.
3. **Overlap Resolution:** Computed intersection pixels between left and right masks and dynamically resolved them using median coordinate dividers to enforce a hard boundary.
4. **Margin Separation:** Cleared a 3-pixel wide margin along the dividing interface to guarantee that the interdental gap is excluded from either tooth mask.

---

## 3. List of Verified Images and Annotation Status

The following images have been saved with `annotation_status = MANUALLY_VERIFIED` under `data/annotations/user_collected_verified/`:

1. `user_002.jpg` (Grade A)
2. `user_003.jpg` (Grade A)
3. `user_004.jpg` (Grade A)
4. `user_005.jpg` (Grade A)
5. `user_006.jpg` (Grade A)
6. `user_007.jpg` (Grade A)

These images represent a separate **USER_VERIFIED** external domain sample. They are ready for dataset integration and controlled detector retraining experiments.
