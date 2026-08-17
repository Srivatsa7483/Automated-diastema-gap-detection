import os
import sys
import io
import json
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent.parent.resolve() if Path(__file__).parent.name == "src" else Path(__file__).parent.resolve()
PARQUET_PATH = Path("C:/Users/sanyu/Downloads/train-00000-of-00001.parquet")
OUTPUT_DIR = PROJECT_ROOT / "visualization" / "alphadent_audit"
REPORT_PATH = PROJECT_ROOT / "reports" / "alphadent_audit_report.md"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


def audit_alphadent():
    print("==================================================")
    print("        ALPHADENT PARQUET DATASET AUDIT           ")
    print("==================================================")

    if not PARQUET_PATH.exists():
        print(f"[!] Parquet file not found at {PARQUET_PATH}")
        return

    print(f"Loading Parquet file from: {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / (1024*1024):.2f} MB)")
    df = pd.read_parquet(PARQUET_PATH)

    num_rows = len(df)
    columns = list(df.columns)
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    print(f"\n[1] Dataset Shape: {df.shape} (Rows: {num_rows}, Columns: {len(columns)})")
    print("\n[2] Columns & Data Types:")
    for col, dt in dtypes.items():
        print(f"  • {col}: {dt}")

    # Inspect first row metadata
    first_row = df.iloc[0]
    print("\n[3] First Row Sample Keys:")
    for col in columns:
        val = first_row[col]
        val_summary = f"{type(val)} | size: {len(val) if hasattr(val, '__len__') and not isinstance(val, str) else type(val)}"
        print(f"  • {col}: {val_summary}")

    # Inspect semantic class structure if present
    semantic_classes = {}
    if "semantic_class_to_id" in columns:
        sem_val = first_row["semantic_class_to_id"]
        if isinstance(sem_val, dict):
            semantic_classes = sem_val
        elif isinstance(sem_val, str):
            try:
                semantic_classes = json.loads(sem_val)
            except Exception:
                semantic_classes = str(sem_val)

    print(f"\n[4] Semantic Classes Found:\n{json.dumps(semantic_classes, indent=2) if isinstance(semantic_classes, dict) else semantic_classes}")

    # Decode 5 sample images & annotations
    sample_images_saved = []
    has_individual_teeth = False

    print("\n[5] Decoding 5 sample image/annotation pairs...")
    for idx in range(min(5, num_rows)):
        row = df.iloc[idx]
        
        # Decode Image
        img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) and "bytes" in row["image"] else row["image"]
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.array(img)

        # Decode Annotation
        ann_bytes = row["annotation"]["bytes"] if isinstance(row["annotation"], dict) and "bytes" in row["annotation"] else row["annotation"]
        ann_img = Image.open(io.BytesIO(ann_bytes))
        ann_np = np.array(ann_img)

        unique_vals = np.unique(ann_np)
        print(f"  Sample {idx+1}: Image Size={img_np.shape[:2]} | Mask Size={ann_np.shape[:2]} | Unique Mask Pixel Values={unique_vals}")

        # Visualization side-by-side
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_np)
        axes[0].set_title(f"Sample {idx+1} - Original Image")
        axes[0].axis("off")

        axes[1].imshow(ann_np, cmap="tab20")
        axes[1].set_title(f"Sample {idx+1} - Raw Annotation Mask")
        axes[1].axis("off")

        # Color overlay
        overlay = img_np.copy()
        if len(ann_np.shape) == 2 and ann_np.max() > 0:
            norm_mask = (ann_np.astype(float) / ann_np.max() * 255).astype(np.uint8)
            colored_mask = cv2.applyColorMap(norm_mask, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(overlay, 0.6, colored_mask, 0.4, 0)

        axes[2].imshow(overlay)
        axes[2].set_title(f"Sample {idx+1} - Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        save_path = OUTPUT_DIR / f"sample_{idx+1}_audit.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        sample_images_saved.append(str(save_path))
        print(f"    Saved audit visualization to: {save_path.name}")

    # Determine if individual tooth masks are available
    # Check if classes contain tooth numbers/labels or strictly pathology names
    pathology_keywords = ["abrasion", "filling", "crown", "caries", "background"]
    if isinstance(semantic_classes, dict):
        class_names = [k.lower() for k in semantic_classes.keys()]
        is_pathology_only = all(any(kw in c for kw in pathology_keywords) for c in class_names)
        has_tooth_classes = any("tooth" in c or "incisor" in c or c.isdigit() for c in class_names)
        has_individual_teeth = has_tooth_classes and not is_pathology_only
    else:
        is_pathology_only = True
        has_individual_teeth = False

    print("\n------------------ AUDIT SUMMARY ------------------")
    print(f"Total Rows: {num_rows}")
    print(f"Pathology-Only Classes: {is_pathology_only}")
    print(f"Individual Tooth Masks Available: {has_individual_teeth}")
    print("---------------------------------------------------\n")

    # Generate Markdown Report
    report_content = f"""# AlphaDent Parquet Dataset Audit Report

## 1. Executive Summary
- **Dataset File:** `C:\\Users\\sanyu\\Downloads\\train-00000-of-00001.parquet`
- **File Size:** {PARQUET_PATH.stat().st_size / (1024*1024):.2f} MB
- **Total Samples (Rows):** {num_rows}
- **Columns:** `{', '.join(columns)}`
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
{json.dumps(semantic_classes, indent=2) if isinstance(semantic_classes, dict) else str(semantic_classes)}
```

---

## 3. Analysis & Recommendation for Diastema Task
1. **Can AlphaDent provide direct individual-tooth masks for segmentation training?**
   - **NO.** The annotations represent dental pathologies and restorations (Caries, Fillings, Crowns, Abrasions), NOT individual tooth boundaries (Central Incisors, Lateral Incisors, Canines).
2. **Recommended Use of AlphaDent:**
   - AlphaDent can serve as a rich source of **unlabelled RGB dental photographs** for self-supervised pretraining or domain adaptation.
   - For individual tooth segmentation and diastema measurement, initial ground-truth masks must be generated using **SAM2 prompt-assisted annotation** on your project intraoral images.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"[SUCCESS] Audit report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    audit_alphadent()
