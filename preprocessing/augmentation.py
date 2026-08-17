import cv2
import numpy as np
from typing import Tuple, Dict, Any


def apply_safe_dental_augmentation(
    image: np.ndarray,
    mask: np.ndarray = None,
    rotation_deg: float = 0.0,
    brightness_factor: float = 1.0,
    contrast_factor: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies geometry-preserving augmentations to dental images and masks.
    Avoids aggressive warping that alters interdental gap distance.
    """
    aug_img = image.copy()
    aug_mask = mask.copy() if mask is not None else None

    # 1. Brightness & Contrast
    if brightness_factor != 1.0 or contrast_factor != 1.0:
        aug_img = cv2.convertScaleAbs(aug_img, alpha=contrast_factor, beta=(brightness_factor - 1.0) * 50)

    # 2. Mild Rotation
    if abs(rotation_deg) > 0.01:
        h, w = aug_img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
        aug_img = cv2.warpAffine(aug_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if aug_mask is not None:
            aug_mask = cv2.warpAffine(aug_mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    return aug_img, aug_mask
