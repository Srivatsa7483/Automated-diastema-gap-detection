"""
SegFormer Segmentation Model Interface.
Wraps Hugging Face SegFormer for semantic tooth region segmentation.
Lightweight transformer with hierarchical encoder — suitable for limited-data dental tasks.
"""
from typing import Dict, Any, List, Optional
import numpy as np
from .base_segmenter import BaseSegmenter


class SegFormerSegmenter(BaseSegmenter):
    """
    SegFormer wrapper for tooth region segmentation.
    
    SegFormer combines a hierarchical transformer encoder with a lightweight
    MLP decoder. It is notably more computationally efficient than Mask2Former
    and handles small training sets well with pre-trained weights.
    
    Reference: Xie et al., 2021 — "SegFormer: Simple and Efficient Design for Semantic Segmentation"
    HuggingFace: nvidia/segformer-b2-finetuned-ade-512-512 (starting checkpoint)
    """

    DEFAULT_CHECKPOINT = "nvidia/segformer-b2-finetuned-ade-512-512"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        input_size: tuple = (512, 512),
        device: str = "cpu",
        num_labels: int = 2,
        confidence_threshold: float = 0.5
    ):
        super().__init__("SegFormer", input_size, device)
        self.checkpoint = checkpoint
        self.num_labels = num_labels
        self.confidence_threshold = confidence_threshold
        self._last_masks: List[np.ndarray] = []
        self._last_scores: List[float] = []
        self.processor = None

    def load_model(self, weights_path: Optional[str] = None) -> bool:
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            import torch
            checkpoint = weights_path or self.checkpoint
            self.processor = SegformerImageProcessor.from_pretrained(checkpoint)
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint,
                num_labels=self.num_labels,
                ignore_mismatched_sizes=True
            )
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            print(f"[SegFormer] Model loaded from: {checkpoint}")
            return True
        except Exception as e:
            print(f"[SegFormer] Load failed: {e}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("SegFormer model not loaded. Call load_model() first.")
        import torch
        import torch.nn.functional as F
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = F.interpolate(
            logits, size=image.shape[:2], mode="bilinear", align_corners=False
        )
        seg_map = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        # Extract tooth region as binary mask (class 1 = tooth)
        tooth_mask = ((seg_map == 1).astype(np.uint8) * 255)
        prob_map = torch.softmax(upsampled, dim=1)[0, 1].cpu().numpy()

        self._last_masks = [tooth_mask]
        self._last_scores = [float(prob_map.mean())]

        return {
            "masks": self._last_masks,
            "scores": self._last_scores,
            "labels": ["tooth"],
            "prob_map": prob_map,
            "model": self.model_name
        }

    def get_masks(self) -> List[np.ndarray]:
        return self._last_masks

    def get_confidence(self) -> List[float]:
        return self._last_scores
