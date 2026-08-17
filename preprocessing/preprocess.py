import cv2
import numpy as np
from typing import Tuple, Dict, Any


def preprocess_intraoral_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    apply_clahe: bool = True,
    apply_denoise: bool = True,
    clahe_clip_limit: float = 2.0,
    denoise_h: float = 7.0
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Applies lightweight, geometry-preserving preprocessing to RGB intraoral dental photographs.
    
    Args:
        image: RGB or BGR uint8 input image array.
        target_size: (width, height) target dimensions.
        apply_clahe: Whether to apply CLAHE on LAB luminance channel.
        apply_denoise: Whether to apply edge-preserving bilateral filter.
        clahe_clip_limit: Clip limit for CLAHE equalization.
        denoise_h: Filter strength parameter.
        
    Returns:
        processed_image: Processed, padded RGB/BGR image array.
        metadata: Scale, padding, and original size info for coordinate mapping.
    """
    orig_h, orig_w = image.shape[:2]

    # 1. Bilateral / Edge-Preserving Denoising
    output_img = image.copy()
    if apply_denoise:
        output_img = cv2.bilateralFilter(output_img, d=7, sigmaColor=denoise_h * 5, sigmaSpace=denoise_h * 5)

    # 2. Mild CLAHE Contrast Enhancement on Luminance
    if apply_clahe:
        if len(output_img.shape) == 3:
            lab = cv2.cvtColor(output_img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
            l_enhanced = clahe.apply(l)
            enhanced_lab = cv2.merge((l_enhanced, a, b))
            output_img = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        else:
            clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
            output_img = clahe.apply(output_img)

    # 3. Aspect-Ratio Preserving Resize & Letterbox Padding
    target_w, target_h = target_size
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))

    resized = cv2.resize(output_img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    pad_w = (target_w - new_w) // 2
    pad_h = (target_h - new_h) // 2

    if len(image.shape) == 3:
        padded_image = np.full((target_h, target_w, image.shape[2]), 0, dtype=image.dtype)
        padded_image[pad_h:pad_h + new_h, pad_w:pad_w + new_w, :] = resized
    else:
        padded_image = np.full((target_h, target_w), 0, dtype=image.dtype)
        padded_image[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    metadata = {
        "orig_size": (orig_w, orig_h),
        "target_size": target_size,
        "new_size": (new_w, new_h),
        "scale": scale,
        "pad": (pad_w, pad_h),
        "apply_clahe": apply_clahe,
        "apply_denoise": apply_denoise
    }

    return padded_image, metadata


def unpad_coords(
    bbox: Tuple[float, float, float, float],
    metadata: Dict[str, Any]
) -> Tuple[float, float, float, float]:
    """
    Maps bounding box coordinates from padded preprocessed space back to original raw image coordinates.
    """
    scale = metadata["scale"]
    pad_w, pad_h = metadata["pad"]
    x1, y1, x2, y2 = bbox

    orig_x1 = max(0.0, (x1 - pad_w) / scale)
    orig_y1 = max(0.0, (y1 - pad_h) / scale)
    orig_x2 = min(float(metadata["orig_size"][0]), (x2 - pad_w) / scale)
    orig_y2 = min(float(metadata["orig_size"][1]), (y2 - pad_h) / scale)

    return (orig_x1, orig_y1, orig_x2, orig_y2)
