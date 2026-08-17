"""
Creates the manual verification subset (12 selected high-quality cases).
Copies masks and JSON metadata from data/annotations/pseudo_labels/
to data/annotations/verified_pseudo_labels/.
"""
import os
import shutil
import json
from pathlib import Path

PROJECT_ROOT = Path("c:/Users/sanyu/OneDrive/Desktop/Automated diastema")
PSEUDO_DIR = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels"
VERIFIED_DIR = PROJECT_ROOT / "data" / "annotations" / "verified_pseudo_labels"

VERIFIED_DIR.mkdir(parents=True, exist_ok=True)

# Select 12 representative cases classified as 'A' (Good)
SELECTED_CASES = [
    "benchmarking_002",
    "benchmarking_003",
    "benchmarking_005",
    "benchmarking_006",
    "benchmarking_007",
    "benchmarking_009",
    "benchmarking_010",
    "benchmarking_011",
    "benchmarking_012",
    "benchmarking_013",
    "benchmarking_014",
    "benchmarking_015"
]

def main():
    print("=" * 60)
    print("  CREATING REPRESENTATIVE VERIFIED PSEUDO-LABEL SUBSET")
    print("=" * 60)
    
    copied = 0
    for case in SELECTED_CASES:
        json_file = f"{case}_annotation.json"
        src_json = PSEUDO_DIR / json_file
        
        if not src_json.exists():
            print(f"Warning: Source annotation {src_json} does not exist.")
            continue
            
        with open(src_json, "r") as f:
            data = json.load(f)
            
        mask_l_file = data["mask_left_file"]
        mask_r_file = data["mask_right_file"]
        
        src_mask_L = PSEUDO_DIR / mask_l_file
        src_mask_R = PSEUDO_DIR / mask_r_file
        
        # Define destination paths
        dest_json = VERIFIED_DIR / json_file
        dest_mask_L = VERIFIED_DIR / mask_l_file
        dest_mask_R = VERIFIED_DIR / mask_r_file
        
        # Copy files
        shutil.copy(src_json, dest_json)
        shutil.copy(src_mask_L, dest_mask_L)
        shutil.copy(src_mask_R, dest_mask_R)
        
        # Update json status
        with open(dest_json, "r") as f:
            meta = json.load(f)
        meta["status"] = "Verified Subset"
        meta["quality_status"] = "Verified"
        with open(dest_json, "w") as f:
            json.dump(meta, f, indent=4)
            
        copied += 1
        print(f"  [{copied:02d}] Verified subset created: {case}")
        
    print("=" * 60)
    print(f"Successfully copied {copied} cases to verified subset.")
    print(f"Verified subset directory: {VERIFIED_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()
