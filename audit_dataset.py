"""
Dataset audit script.
Analyzes the entire Benchmarking Dataset zip file contents.
"""
import zipfile
import json
import sys
from pathlib import Path

ZIP_PATH = Path("C:/Users/sanyu/Downloads/Benchmarking Dataset.zip")

def run_audit():
    print("=" * 60)
    print("  BENCHMARKING DATASET VALIDITY AUDIT")
    print("=" * 60)
    
    if not ZIP_PATH.exists():
        print(f"Error: ZIP file not found at {ZIP_PATH}")
        return
        
    zf = zipfile.ZipFile(ZIP_PATH)
    
    splits = ['train', 'valid', 'test']
    total_images_all = 0
    total_anns_all = 0
    
    global_categories = {}
    global_cat_counts = {}
    global_images_per_cat = {}
    
    view_image_counts = {}
    view_ann_counts = {}
    
    frontal_positives = 0
    frontal_backgrounds = 0
    frontal_objects = 0
    
    for split in splits:
        json_path = f"Benchmarking Dataset/{split}/coco/{split}.json"
        try:
            with zf.open(json_path) as f:
                coco = json.load(f)
        except KeyError:
            print(f"Split {split} not found in zip.")
            continue
            
        print(f"\nSplit: {split}")
        images = coco['images']
        annotations = coco['annotations']
        categories = {cat['id']: cat for cat in coco['categories']}
        
        print(f"  - Total images: {len(images)}")
        print(f"  - Total annotations: {len(annotations)}")
        
        total_images_all += len(images)
        total_anns_all += len(annotations)
        
        for cid, cat in categories.items():
            global_categories[cid] = cat['name']
            
        # Count annotations per category in this split
        for ann in annotations:
            cid = ann['category_id']
            global_cat_counts[cid] = global_cat_counts.get(cid, 0) + 1
            
        # Group images and annotations by view type based on filename
        for img in images:
            fname = img['file_name'].lower()
            view = "unknown"
            if "frontal" in fname:
                view = "frontal"
            elif "lateral" in fname:
                view = "lateral"
            elif "mandibular" in fname:
                view = "mandibular"
            elif "maxillary" in fname:
                view = "maxillary"
            elif "occlusal" in fname:
                view = "occlusal"
                
            view_image_counts[view] = view_image_counts.get(view, 0) + 1
            
        # Associate annotations with images to analyze view-specific annotations
        img_id_to_view = {}
        for img in images:
            fname = img['file_name'].lower()
            view = "unknown"
            if "frontal" in fname:
                view = "frontal"
            elif "lateral" in fname:
                view = "lateral"
            elif "mandibular" in fname:
                view = "mandibular"
            elif "maxillary" in fname:
                view = "maxillary"
            elif "occlusal" in fname:
                view = "occlusal"
            img_id_to_view[img['id']] = view
            
        # Bounding boxes per view
        for ann in annotations:
            view = img_id_to_view.get(ann['image_id'], "unknown")
            view_ann_counts[view] = view_ann_counts.get(view, 0) + 1
            if view == "frontal":
                frontal_objects += 1
                
        # Analyze frontal view images specifically
        frontal_img_ids = {img['id'] for img in images if 'frontal' in img['file_name'].lower()}
        frontal_annotated_img_ids = set()
        for ann in annotations:
            if ann['image_id'] in frontal_img_ids:
                frontal_annotated_img_ids.add(ann['image_id'])
                
        frontal_positives += len(frontal_annotated_img_ids)
        frontal_backgrounds += (len(frontal_img_ids) - len(frontal_annotated_img_ids))
        
    print("\n" + "="*60)
    print("  GLOBAL SUMMARY STATS")
    print("="*60)
    print(f"Total images across all splits: {total_images_all}")
    print(f"Total annotations across all splits: {total_anns_all}")
    
    print("\nCategories definition in COCO:")
    for cid, name in global_categories.items():
        print(f"  Category ID {cid}: {name} ({global_cat_counts.get(cid, 0)} annotations)")
        
    print("\nImage count per view type:")
    for view, count in sorted(view_image_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {view:12s}: {count:5d} images ({view_ann_counts.get(view, 0)} annotations)")
        
    print("\nFrontal View Annotation Details:")
    print(f"  - Total frontal images: {frontal_positives + frontal_backgrounds}")
    print(f"  - Positive frontal images (with bbox): {frontal_positives}")
    print(f"  - Background frontal images (no bbox): {frontal_backgrounds}")
    print(f"  - Total frontal annotations (bboxes): {frontal_objects}")

if __name__ == "__main__":
    run_audit()
