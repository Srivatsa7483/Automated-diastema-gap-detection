"""
Base Segmenter Interface — Abstract base class for all segmentation models.
All model implementations must inherit from this class.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np


class BaseSegmenter(ABC):
    """
    Abstract interface for tooth segmentation models.
    All segmentation model wrappers (Mask2Former, SegFormer, U-Net++)
    must implement this interface to ensure interchangeability.
    """

    def __init__(self, model_name: str, input_size: tuple = (640, 640), device: str = "cpu"):
        self.model_name = model_name
        self.input_size = input_size
        self.device = device
        self.model = None
        self.is_loaded = False

    @abstractmethod
    def load_model(self, weights_path: Optional[str] = None) -> bool:
        """
        Load model weights.
        Returns True if loaded successfully, False otherwise.
        """
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Run inference on a preprocessed image.
        
        Args:
            image: RGB uint8 image array (H, W, 3).
            
        Returns:
            Dict with:
              'masks': list of binary mask arrays (H, W) dtype uint8
              'scores': list of confidence scores (float 0-1)
              'labels': list of class labels (str)
              'boxes': list of (x1,y1,x2,y2) bounding boxes
        """
        pass

    @abstractmethod
    def get_masks(self) -> List[np.ndarray]:
        """Return list of predicted instance masks from last predict() call."""
        pass

    @abstractmethod
    def get_confidence(self) -> List[float]:
        """Return list of confidence scores from last predict() call."""
        pass

    def save_prediction(self, output_dir: str, image_name: str) -> Dict[str, str]:
        """Save predicted masks to output directory."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = {}
        for idx, mask in enumerate(self.get_masks()):
            import cv2
            save_path = output_dir / f"{Path(image_name).stem}_{self.model_name}_mask_{idx}.png"
            cv2.imwrite(str(save_path), (mask > 0).astype("uint8") * 255)
            saved[f"mask_{idx}"] = str(save_path)
        return saved

    def __repr__(self):
        status = "loaded" if self.is_loaded else "not loaded"
        return f"{self.__class__.__name__}(model={self.model_name}, device={self.device}, status={status})"
