import cv2
import numpy as np
from typing import Tuple


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    pad_color: Tuple[int, int, int] = (0, 0, 0)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resizes image while preserving aspect ratio and pads to target_size.
    
    Returns:
        padded_image: The resized and padded image.
        scale: Scaling ratio applied.
        pad: (pad_w, pad_h) top-left padding added.
    """
    target_w, target_h = target_size
    h, w = image.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    pad_w = (target_w - new_w) // 2
    pad_h = (target_h - new_h) // 2

    if len(image.shape) == 3:
        padded_image = np.full((target_h, target_w, image.shape[2]), pad_color, dtype=image.dtype)
        padded_image[pad_h:pad_h + new_h, pad_w:pad_w + new_w, :] = resized
    else:
        padded_image = np.full((target_h, target_w), pad_color[0], dtype=image.dtype)
        padded_image[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized

    return padded_image, scale, (pad_w, pad_h)
