import cv2
import numpy as np


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    h_nlm: float = 10.0
) -> np.ndarray:
    """
    Applies edge-preserving noise reduction to dental images.
    
    Args:
        image: Input image (BGR or Grayscale).
        method: Denoising method ('bilateral' or 'nlm').
        d: Diameter of pixel neighborhood (for bilateral).
        sigma_color: Filter sigma in color space.
        sigma_space: Filter sigma in coordinate space.
        h_nlm: Filter strength for Non-Local Means.
    """
    if method.lower() == "bilateral":
        if len(image.shape) == 3:
            return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        else:
            return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    elif method.lower() == "nlm":
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, h_nlm, h_nlm, 7, 21)
        else:
            return cv2.fastNlMeansDenoising(image, None, h_nlm, 7, 21)
    else:
        raise ValueError(f"Unsupported denoising method: {method}")
