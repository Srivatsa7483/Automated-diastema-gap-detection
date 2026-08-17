"""
U-Net++ Segmentation Model Interface.
CNN-based nested U-Net architecture — strong baseline for medical image segmentation.
"""
from typing import Dict, Any, List, Optional
import numpy as np
from .base_segmenter import BaseSegmenter


class UNetPlusPlusSegmenter(BaseSegmenter):
    """
    U-Net++ wrapper for tooth boundary segmentation.
    
    U-Net++ uses nested skip connections and dense feature reuse to recover
    fine-grained boundary details. It is particularly effective on small
    medical imaging datasets and provides sharper tooth contour predictions
    than vanilla U-Net.
    
    Reference: Zhou et al., 2018 — "UNet++: A Nested U-Net Architecture"
    Implementation: segmentation_models_pytorch
    """

    def __init__(
        self,
        encoder_name: str = "efficientnet-b2",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 2,
        input_size: tuple = (512, 512),
        device: str = "cpu",
        confidence_threshold: float = 0.5
    ):
        super().__init__("U-Net++", input_size, device)
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.in_channels = in_channels
        self.classes = classes
        self.confidence_threshold = confidence_threshold
        self._last_masks: List[np.ndarray] = []
        self._last_scores: List[float] = []

    def load_model(self, weights_path: Optional[str] = None) -> bool:
        try:
            import segmentation_models_pytorch as smp
            import torch
            self.model = smp.UnetPlusPlus(
                encoder_name=self.encoder_name,
                encoder_weights=self.encoder_weights if weights_path is None else None,
                in_channels=self.in_channels,
                classes=self.classes,
                activation=None
            )
            if weights_path and Path(weights_path).exists():
                state = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state)
                print(f"[U-Net++] Loaded weights from: {weights_path}")
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            print(f"[U-Net++] Model ready. Encoder: {self.encoder_name}")
            return True
        except Exception as e:
            print(f"[U-Net++] Load failed: {e}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("U-Net++ model not loaded. Call load_model() first.")
        import torch
        import torch.nn.functional as F
        import cv2

        resized = cv2.resize(image, self.input_size)
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)

        probs = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        upsampled = cv2.resize(probs, (image.shape[1], image.shape[0]))
        binary_mask = ((upsampled >= self.confidence_threshold).astype(np.uint8) * 255)

        self._last_masks = [binary_mask]
        self._last_scores = [float(upsampled.mean())]

        return {
            "masks": self._last_masks,
            "scores": self._last_scores,
            "labels": ["tooth"],
            "prob_map": upsampled,
            "model": self.model_name
        }

    def get_masks(self) -> List[np.ndarray]:
        return self._last_masks

    def get_confidence(self) -> List[float]:
        return self._last_scores


from pathlib import Path
