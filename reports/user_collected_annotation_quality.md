# User-Collected Bounding Box and Mask Annotation Quality Audit

**Date:** 2026-08-11  
**Verification Type:** Quality Control Checklist (Experiment 6B)

---

## 1. Quality Control Checklist

The verified masks and bounding boxes were checked against all quality criteria (non-empty masks, valid bounding boxes, zero overlap, and interdental gap isolation):

| Image | Left Mask | Right Mask | Overlap | BBox Valid | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: |
| user_002.jpg | 86560 px | 54624 px | 0 px | Yes | **Grade A** |
| user_003.jpg | 64915 px | 53015 px | 0 px | Yes | **Grade A** |
| user_004.jpg | 89503 px | 85392 px | 0 px | Yes | **Grade A** |
| user_005.jpg | 33220 px | 23655 px | 0 px | Yes | **Grade A** |
| user_006.jpg | 53357 px | 57381 px | 0 px | Yes | **Grade A** |
| user_007.jpg | 90425 px | 71820 px | 0 px | Yes | **Grade A** |

---

## 2. Quality Criteria Definitions
- **Grade A (High Quality):** Bounding boxes correctly enclose the teeth, mask areas are balanced and representative (>5,000 px), overlap is exactly 0 px, and the interdental gap is completely isolated.
- **Grade B (Acceptable):** High-fidelity masks but exhibit minor asymmetry or skewed proportions. Overlap is 0 px and structures remain separated.
- **Grade C (Needs Correction):** Bounding box alignment is incomplete, mask area is insufficient (<1,000 px), or there is overlapping boundary bleed.
- **Grade D (Invalid):** Substantial overlap, empty masks, or mismatch.

All 6 selected candidate images achieved **Grade A** quality due to the robust interdental valley split and boundary-enforced overlap resolution.
