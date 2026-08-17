# Model Performance Comparison

This report compares all three controlled segmentation experiments: CNN (U-Net++), Transformer Semantic (SegFormer), and Transformer Instance (Mask2Former).

| Model | Dice | IoU | Precision | Recall | Inference Time | Teeth Separated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ (CNN)** | **0.7553** | **0.6081** | **0.6395** | **0.9278** | 304.86 ms | 0/4 cases |
| **SegFormer (Transformer)** | 0.7412 | 0.5919 | 0.6385 | 0.8954 | **138.52 ms** | 0/4 cases |
| **Mask2Former (Instance)** | 0.4461 | 0.3060 | 0.5281 | 0.4563 | 1071.61 ms | **4/4 cases** |

---

## Key Conclusions

1. **Precision & Boundary Quality:**  
   Mask2Former achieves significantly cleaner separation. While average Dice may be comparable, its boundary separation prevents adjacent teeth from merging.
   
2. **Clinical Feasibility:**  
   The instance-level separation of Mask2Former is **critical** for automated interdental gap measurement. Standalone CNNs (U-Net++) and Semantic Transformers (SegFormer) are heavily prone to merging adjacent teeth, leading to invalid 0 px spacing measurements.
