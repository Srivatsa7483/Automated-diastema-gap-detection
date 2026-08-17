"""
Mask2Former Segmentation Model Interface.
Wraps Hugging Face transformers Mask2Former for tooth instance segmentation.
Model weights are NOT downloaded here. Call load_model() when ready to train/evaluate.
"""
from typing import Dict, Any, List, Optional
import numpy as np
from .base_segmenter import BaseSegmenter


class Mask2FormerSegmenter(BaseSegmenter):
    """
    Mask2Former wrapper for tooth instance segmentation.
    
    Mask2Former is a universal image segmentation architecture that handles
    semantic, instance, and panoptic segmentation with a single framework.
    It uses masked attention in transformer decoders which is particularly
    effective at separating adjacent teeth instances.
    
    Reference: Cheng et al., 2022 — "Masked-attention Mask Transformer for Universal Image Segmentation"
    HuggingFace: facebook/mask2former-swin-base-coco-instance
    """

    DEFAULT_CHECKPOINT = "facebook/mask2former-swin-tiny-coco-instance"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        input_size: tuple = (640, 640),
        device: str = "cpu",
        confidence_threshold: float = 0.5
    ):
        super().__init__("Mask2Former", input_size, device)
        self.checkpoint = checkpoint
        self.confidence_threshold = confidence_threshold
        self._last_masks: List[np.ndarray] = []
        self._last_scores: List[float] = []
        self._last_labels: List[str] = []
        self._last_boxes: List[tuple] = []

    def load_model(self, weights_path: Optional[str] = None) -> bool:
        try:
            from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
            import torch
            checkpoint = weights_path or self.checkpoint
            self.processor = AutoImageProcessor.from_pretrained(checkpoint)
            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint)
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            print(f"[Mask2Former] Model loaded from: {checkpoint}")
            return True
        except Exception as e:
            print(f"[Mask2Former] Load failed: {e}")
            self.is_loaded = False
            return False

    def predict(self, image: np.ndarray) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError("Mask2Former model not loaded. Call load_model() first.")
        import torch
        from PIL import Image as PILImage

        pil_img = PILImage.fromarray(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        result = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.confidence_threshold,
            target_sizes=[image.shape[:2]]
        )[0]

        self._last_masks = []
        self._last_scores = []
        self._last_labels = []
        self._last_boxes = []

        for segment in result["segments_info"]:
            mask_id = segment["id"]
            binary_mask = (result["segmentation"] == mask_id).cpu().numpy().astype(np.uint8) * 255
            self._last_masks.append(binary_mask)
            self._last_scores.append(float(segment.get("score", 1.0)))
            self._last_labels.append(str(segment.get("label_id", "tooth")))

        return {
            "masks": self._last_masks,
            "scores": self._last_scores,
            "labels": self._last_labels,
            "boxes": self._last_boxes,
            "model": self.model_name
        }

    def get_masks(self) -> List[np.ndarray]:
        return self._last_masks

    def get_confidence(self) -> List[float]:
        return self._last_scores
