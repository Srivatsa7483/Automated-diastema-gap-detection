"""
Dataset Inspection Script for Dental Diastema Analysis.
Scans raw image folders (labelled and unlabelled) and reports image count,
dimensions, color spaces, and measurement ground-truth entries.
"""

import os
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.resolve()
LABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"
UNLABELLED_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled"


def inspect_directory(directory_path: Path, tag: str):
    print(f"\n--- Inspecting {tag} Directory: {directory_path} ---")
    if not directory_path.exists():
        print(f"[!] Directory does not exist yet. Creating {directory_path}")
        directory_path.mkdir(parents=True, exist_ok=True)
        return []

    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".dcm"}
    image_files = [
        f for f in directory_path.iterdir()
        if f.is_file() and f.suffix.lower() in valid_extensions
    ]

    print(f"Total images found: {len(image_files)}")

    metadata_list = []
    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                info = {
                    "filename": img_path.name,
                    "path": str(img_path),
                    "size": img.size,  # (width, height)
                    "mode": img.mode,
                    "format": img.format
                }
                metadata_list.append(info)
                print(f"  • {img_path.name}: {img.size[0]}x{img.size[1]} | Mode: {img.mode} | Format: {img.format}")
        except Exception as e:
            print(f"  [!] Could not open {img_path.name}: {e}")

    return metadata_list


def main():
    print("==================================================")
    print("       DIATEMA AI - DATASET INSPECTION TOOL       ")
    print("==================================================")

    labelled_info = inspect_directory(LABELLED_DIR, "Labelled")
    unlabelled_info = inspect_directory(UNLABELLED_DIR, "Unlabelled")

    print("\n------------------ DATASET SUMMARY ------------------")
    print(f"Measurement-Labelled Images Count: {len(labelled_info)}")
    print(f"Unlabelled Images Count          : {len(unlabelled_info)}")
    print(f"Total Raw Dental Images          : {len(labelled_info) + len(unlabelled_info)}")
    print("-----------------------------------------------------\n")


if __name__ == "__main__":
    main()
