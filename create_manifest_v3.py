import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
MANIFEST_V1_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest.csv"
MANIFEST_V3_PATH = PROJECT_ROOT / "data" / "metadata" / "dataset_manifest_v3.csv"

def create_manifest_v3():
    print("=" * 60)
    print("  CREATING DATASET MANIFEST V3")
    print("=" * 60)
    
    rows_v3 = []
    
    # 1. Load V1 manifest cases
    with open(MANIFEST_V1_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["image_id"]
            label_status = row["label_status"]
            source_ds = row["source_dataset"]
            source_file = row["source_file"]
            
            # Map source
            if source_ds == "project_ground_truth":
                source = "GROUND_TRUTH"
            else:
                source = "BENCHMARKING_DATASET"
                
            # Map dataset role
            dataset_role = label_status
            
            # Map split
            if label_status == "GROUND_TRUTH":
                split = "test"
            elif label_status == "MANUALLY_VERIFIED":
                # Original validation IDs
                if img_id in ["benchmarking_012", "benchmarking_013", "benchmarking_014", "benchmarking_015"]:
                    split = "val"
                else:
                    split = "train"
            elif label_status in ["AUTO_GOOD", "AUTO_ACCEPTABLE"]:
                split = "train"
            else:
                split = "exclude"
                
            # Map mask paths
            if split == "exclude":
                mask_left = ""
                mask_right = ""
            elif label_status == "GROUND_TRUTH":
                mask_left = f"data/annotations/segmentation/{img_id}_tooth_left.png"
                mask_right = f"data/annotations/segmentation/{img_id}_tooth_right.png"
            elif label_status == "MANUALLY_VERIFIED":
                mask_left = f"data/annotations/verified_pseudo_labels/{img_id}_tooth_left.png"
                mask_right = f"data/annotations/verified_pseudo_labels/{img_id}_tooth_right.png"
            else:
                mask_left = f"data/annotations/pseudo_labels/{img_id}_tooth_left.png"
                mask_right = f"data/annotations/pseudo_labels/{img_id}_tooth_right.png"
                
            rows_v3.append({
                "image_id": img_id,
                "filename": source_file,
                "source": source,
                "annotation_status": label_status,
                "dataset_role": dataset_role,
                "split": split,
                "mask_left": mask_left,
                "mask_right": mask_right
            })
            
    # 2. Add User-Collected Verified/Unlabelled Images
    # user_001 is rejected
    rows_v3.append({
        "image_id": "user_collected_001",
        "filename": "user_001.jpg",
        "source": "USER_COLLECTED",
        "annotation_status": "REJECTED",
        "dataset_role": "REJECTED",
        "split": "exclude",
        "mask_left": "",
        "mask_right": ""
    })
    
    # user_002 to user_007 are USER_VERIFIED
    for idx in range(2, 8):
        img_id = f"user_collected_{idx:03d}"
        filename = f"user_{idx:03d}.jpg"
        
        mask_left = f"data/annotations/user_collected_verified/segmentation/user_{idx:03d}_tooth_left.png"
        mask_right = f"data/annotations/user_collected_verified/segmentation/user_{idx:03d}_tooth_right.png"
        
        rows_v3.append({
            "image_id": img_id,
            "filename": filename,
            "source": "USER_COLLECTED",
            "annotation_status": "USER_VERIFIED",
            "dataset_role": "USER_VERIFIED",
            "split": "train",
            "mask_left": mask_left,
            "mask_right": mask_right
        })
        
    # Write V3 manifest CSV
    fieldnames = ["image_id", "filename", "source", "annotation_status", "dataset_role", "split", "mask_left", "mask_right"]
    with open(MANIFEST_V3_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_v3)
        
    print(f"Dataset manifest V3 successfully written: {MANIFEST_V3_PATH} ({len(rows_v3)} rows)")

if __name__ == "__main__":
    create_manifest_v3()
