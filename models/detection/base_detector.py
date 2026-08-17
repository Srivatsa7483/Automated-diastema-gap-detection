"""
Base Detector Interface — Abstract base class for all detection models.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


class BaseDetector(ABC):
    def __init__(self, model_name: str, input_size: tuple = (640, 640), device: str = "cpu"):
        self.model_name = model_name
        self.input_size = input_size
        self.device = device
        self.model = None
        self.is_loaded = False

    @abstractmethod
    def load_model(self, weights_path: Optional[str] = None) -> bool:
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Returns:
            'boxes'   : list of (x1, y1, x2, y2) float
            'scores'  : list of float confidence scores
            'labels'  : list of int class IDs
        """
        pass

    @abstractmethod
    def get_boxes(self) -> List[Tuple[float, float, float, float]]:
        pass

    @abstractmethod
    def get_confidence(self) -> List[float]:
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}(model={self.model_name}, loaded={self.is_loaded})"
