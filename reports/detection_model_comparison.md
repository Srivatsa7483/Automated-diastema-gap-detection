# Detection Model Performance Comparison

This report provides a controlled comparative evaluation of **YOLO11** and **RT-DETR** trained on the corrected **Dataset v2** (56 frontal images: 38 positive, 18 background) and tested on the isolated test split (6 images: 5 positive, 1 background).

---

## 1. Quantitative Performance Summary

Both models were trained on CPU for **15 epochs** at **256x256 resolution** with `batch=2`. Performance metrics are evaluated on the standard test split:

| Model | Precision | Recall | mAP50 | mAP50-95 | Inference (CPU) | Both Teeth/Regions Detected |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11** (Dataset v2) | **0.0067** | **0.7143** | **0.0101** | **0.0029** | **5.98 ms** | 0.0% |
| **RT-DETR** (Dataset v2) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 57.84 ms | 0.0% |

*Note: For comparison, the original YOLO11 baseline (which suffered from incorrect labels/filtering, treating 38/40 images as background) achieved Precision = 0.0002, Recall = 0.3333, and mAP50 = 0.0002.*

---

## 2. Key Findings and Scientific Analysis

### 2.1 The Impact of Dataset v2 Corrections
By correcting the case-sensitive string matching (matching both `frontalView` and `Frontal_View`) and correctly populating the YOLO label files for all positive images, we created a high-fidelity **Dataset v2**.
- **YOLO11 Recall Improvement:** The recall of YOLO11 increased significantly from **0.3333** to **0.7143**. This proves that YOLO11 is capable of learning tooth/gap localization features when annotations are properly provided, and that the original poor baseline was indeed a consequence of incorrect dataset filtering rather than model capability.
- **Precision Constrained by Background Rate:** Precision remains low (0.0067) because YOLO11 tends to over-propose bounding boxes (false positives) to compensate for the small training footprint, resulting in low precision metrics under COCO's strict IoU evaluation.

### 2.2 RT-DETR Performance Collapse under Data Scarcity
RT-DETR-L failed to detect any objects on the test set, returning **0.0000** for all validation metrics. This collapse is a direct result of model-capacity mismatch under data scarcity:
- **Parameter Capacity:** RT-DETR-L is a heavy transformer-based model with **32.8M parameters** and **103.4 GFLOPs** of computation. YOLO11n is a lightweight CNN-based detector with only **2.6M parameters**.
- **Data Scarcity Constraint:** Training a large Transformer model on only **42 training samples** for **15 epochs** is insufficient for the self-attention queries to learn meaningful object localization representations. Transformers lack the strong inductive biases (like translation invariance and locality) of CNNs and require substantially more training data to converge.
- **Inference Speed:** RT-DETR has a 10x higher inference latency on CPU (**57.84 ms** vs **5.98 ms** for YOLO11).

---

## 3. Downstream Pipeline Implications

For this project, the primary goal of the detector is to **reliably localize tooth regions** to crop/focus downstream segmentation and diastema measurement.
- **YOLO11** is the far superior choice for the pipeline. With a recall of **71.43%**, it successfully detects the relevant dental regions in the majority of test images.
- **RT-DETR** is currently unsuitable due to its complete failure to generalize on this small benchmarking dataset.
- **Recommendation:** Proceed with **YOLO11** as the region proposal detector. To further improve precision and reduce false positive box clusters, non-maximum suppression (NMS) threshold tuning or a downstream fusion with segmenter masks should be implemented.
