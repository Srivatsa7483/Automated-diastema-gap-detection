"""
RT-DETR Tooth Detector Interface.
Uses Ultralytics RT-DETR (Real-Time Detection Transformer) for global-context tooth detection.
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
from .base_detector import BaseDetector


class RTDETRDetector(BaseDetector):
    """
    RT-DETR detector wrapper for individual tooth localization.
    
    RT-DETR combines CNN feature extraction with transformer-based global
    context modeling. It is particularly effective when multiple adjacent
    teeth must be distinguished simultaneously — complementing YOLO11's
    local-feature strengths.
    
    Reference: Zhao et al., 2024 — "DETRs Beat YOLOs on Real-time Object Detection"
    """

    DEFAULT_WEIGHTS = "rtdetr-l.pt"

    def __init__(self, weights: str = DEFAULT_WEIGHTS, input_size: tuple = (640, 640),
                 device: str = "cpu", confidence_threshold: float = 0.35):
        super().__init__("RT-DETR", input_size, device)
        self.weights = weights
        self.confidence_threshold = confidence_threshold
        self._last_boxes: List[Tuple] = []
        self._last_scores: List[float] = []
        self._last_labels: List[int] = []

    def load_model(self, weights_path: Optional[str] = None) -> bool:
        try:
            from ultralytics import RTDETR
            path = weights_path or self.weights
            self.model = RTDETR(path)
            self.is_loaded = True
            print(f"[RT-DETR] Model loaded: {path}")
            return True
        except Exception as e:
            print(f"[RT-DETR] Load failed: {e}")
            return False

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("RT-DETR model not loaded.")
        results = self.model.predict(
            source=image,
            imgsz=self.input_size[0],
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False
        )[0]

        self._last_boxes = []
        self._last_scores = []
        self._last_labels = []

        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                self._last_boxes.append((x1, y1, x2, y2))
                self._last_scores.append(conf)
                self._last_labels.append(cls)

        return {"boxes": self._last_boxes, "scores": self._last_scores,
                "labels": self._last_labels, "model": self.model_name}

    def get_boxes(self): return self._last_boxes
    def get_confidence(self): return self._last_scores
