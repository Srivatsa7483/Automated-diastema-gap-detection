import os
import json
from pathlib import Path
import cv2
import numpy as np
from typing import Tuple, Dict, Any, List, Optional


class SAM2AnnotationAssistant:
    """
    Prompt-Assisted SAM2 Annotation Assistant for Tooth Segmentation.
    Uses SAM2 / Prompt Segmentation (with GrabCut / Adaptive Contour fallback)
    to convert bounding box / point prompts into pixel-accurate tooth instance masks.
    """

    def __init__(self, use_sam2_model: bool = False):
        self.use_sam2_model = use_sam2_model
        self.sam2_predictor = None

        if use_sam2_model:
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                # Check for SAM2 weights if available
                checkpoint = "sam2_hiera_small.pt"
                model_cfg = "sam2_hiera_s.yaml"
                if os.path.exists(checkpoint):
                    sam2_model = build_sam2(model_cfg, checkpoint)
                    self.sam2_predictor = SAM2ImagePredictor(sam2_model)
                    print("[SAM2Assistant] Successfully loaded SAM2 model.")
            except Exception as e:
                print(f"[SAM2Assistant] SAM2 import/load notice: {e}. Utilizing GrabCut & Adaptive Contour prompt generator.")

    def generate_mask_from_box(
        self,
        image: np.ndarray,
        bbox: Tuple[float, float, float, float],
        positive_points: Optional[List[Tuple[int, int]]] = None
    ) -> np.ndarray:
        """
        Generates binary tooth mask within bounding box prompt.
        
        Args:
            image: BGR or RGB uint8 image array.
            bbox: (x1, y1, x2, y2) bounding box prompt.
            positive_points: Optional foreground prompt points inside the tooth.
            
        Returns:
            binary_mask: uint8 array (255 inside tooth mask, 0 elsewhere).
        """
        x1, y1, x2, y2 = map(int, bbox)
        h, w = image.shape[:2]

        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 5, min(w, x2))
        y2 = max(y1 + 5, min(h, y2))

        # If SAM2 predictor is available
        if self.sam2_predictor is not None:
            try:
                self.sam2_predictor.set_image(image)
                box_np = np.array([x1, y1, x2, y2])
                masks, scores, _ = self.sam2_predictor.predict(box=box_np, multimask_output=False)
                return (masks[0] * 255).astype(np.uint8)
            except Exception as e:
                print(f"[SAM2Predictor] SAM2 inference failed: {e}. Falling back to GrabCut refinement.")

        # GrabCut & Adaptive Edge Refinement Fallback
        mask_grab = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        rect = (x1, y1, x2 - x1, y2 - y1)
        try:
            cv2.grabCut(image, mask_grab, rect, bgd_model, fgd_model, iterCount=5, mode=cv2.GC_INIT_WITH_RECT)
            binary_mask = np.where((mask_grab == 2) | (mask_grab == 0), 0, 255).astype(np.uint8)
        except Exception:
            binary_mask = np.zeros((h, w), np.uint8)
            binary_mask[y1:y2, x1:x2] = 255

        # Morphological Smoothing to keep clean tooth boundaries
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

        return binary_mask

    @staticmethod
    def save_verified_annotation(
        output_dir: Path,
        image_name: str,
        mask_left: np.ndarray,
        mask_right: np.ndarray,
        box_left: Tuple[float, float, float, float],
        box_right: Tuple[float, float, float, float],
        metadata: Dict[str, Any] = None
    ) -> Dict[str, str]:
        """
        Saves verified tooth masks and detection bounding boxes into repository data folders.
        Never overwrites original raw images or ground-truth measurements.
        """
        seg_dir = output_dir / "annotations" / "segmentation"
        det_dir = output_dir / "annotations" / "detection"
        seg_dir.mkdir(parents=True, exist_ok=True)
        det_dir.mkdir(parents=True, exist_ok=True)

        base_name = Path(image_name).stem

        # Save Masks as PNG
        path_mask_L = seg_dir / f"{base_name}_tooth_left.png"
        path_mask_R = seg_dir / f"{base_name}_tooth_right.png"

        cv2.imwrite(str(path_mask_L), (mask_left > 0).astype(np.uint8) * 255)
        cv2.imwrite(str(path_mask_R), (mask_right > 0).astype(np.uint8) * 255)

        # Save Detection Metadata JSON
        meta_payload = {
            "image_name": image_name,
            "box_left": list(map(float, box_left)),
            "box_right": list(map(float, box_right)),
            "mask_left_file": path_mask_L.name,
            "mask_right_file": path_mask_R.name,
            "metadata": metadata or {},
            "status": "Verified & Usable"
        }

        path_json = det_dir / f"{base_name}_annotation.json"
        with open(path_json, "w", encoding="utf-8") as f:
            json.dump(meta_payload, f, indent=2)

        return {
            "mask_left": str(path_mask_L),
            "mask_right": str(path_mask_R),
            "annotation_json": str(path_json)
        }
