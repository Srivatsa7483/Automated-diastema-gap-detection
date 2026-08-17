"""
Dataset Manifest Label Status Updater.
Maps images to:
- GROUND_TRUTH (the 4 original cases)
- MANUALLY_VERIFIED (the 12 manually verified cases)
- AUTO_GOOD (Class A auto-generated masks)
- AUTO_ACCEPTABLE (Class B auto-generated masks)
- REJECTED (Class C/D poor or invalid masks)
"""
import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
AUDIT_STATS_PATH = Path("C:/Users/sanyu/.gemini/antigravity-ide/brain/2950d60a-eb95-4d57-bf97-185e4e19654c/scratch/audit_stats.json")

# 12 manually verified cases
VERIFIED_CASES = {
    "benchmarking_002", "benchmarking_003", "benchmarking_005",
    "benchmarking_006", "benchmarking_007", "benchmarking_009",
    "benchmarking_010", "benchmarking_011", "benchmarking_012",
    "benchmarking_013", "benchmarking_014", "benchmarking_015"
}

def update_manifest():
    print("=" * 60)
    print("  UPDATING DATASET MANIFEST LABEL STATUS")
    print("=" * 60)

    if not MANIFEST_PATH.exists():
        print(f"Error: Manifest not found at {MANIFEST_PATH}")
        return

    # Load audit classifications
    classifications = {}
    if AUDIT_STATS_PATH.exists():
        with open(AUDIT_STATS_PATH, "r") as f:
            stats = json.load(f)
        for item in stats["details"]:
            classifications[item["image_id"]] = item["classification"]
    else:
        print("Warning: audit_stats.json not found, falling back to default mapping.")

    # Read existing manifest
    rows = []
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            img_id = row["image_id"]
            source_ds = row["source_dataset"]

            # Map status
            if source_ds == "project_ground_truth":
                status = "GROUND_TRUTH"
            elif img_id in VERIFIED_CASES:
                status = "MANUALLY_VERIFIED"
            else:
                audit_cls = classifications.get(img_id, "D")
                if audit_cls == "A":
                    status = "AUTO_GOOD"
                elif audit_cls == "B":
                    status = "AUTO_ACCEPTABLE"
                else:
                    status = "REJECTED"

            row["label_status"] = status
            rows.append(row)

    # Write updated manifest back
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifest successfully updated at: {MANIFEST_PATH}")
    
    # Print statistics of labels
    counts = {}
    for r in rows:
        status = r["label_status"]
        counts[status] = counts.get(status, 0) + 1
    
    print("\nLabel Status Distribution:")
    for k, v in counts.items():
        print(f"  {k:18}: {v} cases")
    print("=" * 60)

if __name__ == "__main__":
    update_manifest()
