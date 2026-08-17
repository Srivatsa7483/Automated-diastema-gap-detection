"""
Segmentation Fusion Module.
Combines probability maps / binary masks from multiple segmentation models.
Fusion strategy must be experimentally selected — not assumed in advance.
"""
import numpy as np
import cv2
from typing import List, Dict, Any, Tuple


class SegmentationFusion:
    """
    Fuses tooth masks from multiple segmentation models.
    
    Supported strategies (configurable):
      1. majority_vote     — pixel is tooth if > 50% of models agree
      2. weighted_avg      — weighted average of probability maps
      3. boundary_aware    — weighted by boundary sharpness score
      4. consensus         — pixel is tooth only if ALL models agree (conservative)
    
    The best strategy must be selected after experimental evaluation.
    Do NOT hardcode a single strategy as the final contribution.
    """

    STRATEGIES = ["majority_vote", "weighted_avg", "boundary_aware", "consensus"]

    def __init__(self, strategy: str = "weighted_avg"):
        if strategy not in self.STRATEGIES:
            raise ValueError(f"strategy must be one of {self.STRATEGIES}")
        self.strategy = strategy

    def fuse(
        self,
        masks: List[np.ndarray],
        prob_maps: List[np.ndarray] = None,
        weights: List[float] = None,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Fuse a list of binary masks (and optional probability maps).

        Args:
            masks      : List of binary uint8 masks (H, W), 255 = tooth, 0 = background.
            prob_maps  : Optional list of float32 probability maps (H, W), values 0-1.
            weights    : Optional per-model weights. Defaults to uniform.
            threshold  : Final binarization threshold for fused probability.

        Returns:
            Dict with:
              'fused_mask'   : Final binary uint8 mask (255 = tooth)
              'fused_prob'   : Float32 probability map
              'strategy'     : Strategy used
              'model_count'  : Number of models fused
        """
        n = len(masks)
        if n == 0:
            raise ValueError("At least one mask required for fusion.")

        h, w = masks[0].shape[:2]
        weights = weights or [1.0 / n] * n

        # Normalize binary masks to 0-1 float
        norm_masks = [(m > 0).astype(np.float32) for m in masks]
        if prob_maps is None:
            prob_maps = norm_masks

        if self.strategy == "majority_vote":
            stack = np.stack(norm_masks, axis=0)
            fused_prob = np.mean(stack, axis=0)
            fused_mask = ((fused_prob >= 0.5).astype(np.uint8) * 255)

        elif self.strategy == "weighted_avg":
            fused_prob = np.zeros((h, w), dtype=np.float32)
            for pm, w_val in zip(prob_maps, weights):
                fused_prob += pm.astype(np.float32) * w_val
            fused_mask = ((fused_prob >= threshold).astype(np.uint8) * 255)

        elif self.strategy == "boundary_aware":
            boundary_weights = []
            for m in masks:
                contours, _ = cv2.findContours(
                    (m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                sharpness = sum(cv2.contourArea(c) for c in contours) if contours else 1.0
                boundary_weights.append(float(sharpness))
            total = sum(boundary_weights) or 1.0
            norm_bw = [bw / total for bw in boundary_weights]
            fused_prob = np.zeros((h, w), dtype=np.float32)
            for pm, bw in zip(prob_maps, norm_bw):
                fused_prob += pm.astype(np.float32) * bw
            fused_mask = ((fused_prob >= threshold).astype(np.uint8) * 255)

        elif self.strategy == "consensus":
            stack = np.stack(norm_masks, axis=0)
            fused_prob = np.mean(stack, axis=0)
            fused_mask = ((np.all(stack > 0, axis=0)).astype(np.uint8) * 255)

        # Morphological smoothing
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fused_mask = cv2.morphologyEx(fused_mask, cv2.MORPH_CLOSE, kernel)

        return {
            "fused_mask": fused_mask,
            "fused_prob": fused_prob,
            "strategy": self.strategy,
            "model_count": n,
            "weights": weights
        }

    def compare_strategies(
        self,
        masks: List[np.ndarray],
        prob_maps: List[np.ndarray] = None,
        gt_mask: np.ndarray = None,
        threshold: float = 0.5
    ) -> Dict[str, Dict]:
        """
        Run all fusion strategies and compute Dice/IoU against ground truth (if available).
        Used for experimental strategy selection.
        """
        results = {}
        for strat in self.STRATEGIES:
            self.strategy = strat
            res = self.fuse(masks, prob_maps, threshold=threshold)
            if gt_mask is not None:
                dice, iou = self._compute_metrics(res["fused_mask"], gt_mask)
                res["dice"] = dice
                res["iou"] = iou
            results[strat] = res
        return results

    @staticmethod
    def _compute_metrics(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
        pred_b = (pred > 0).astype(bool)
        gt_b = (gt > 0).astype(bool)
        intersection = np.logical_and(pred_b, gt_b).sum()
        union = np.logical_or(pred_b, gt_b).sum()
        dice = (2.0 * intersection) / (pred_b.sum() + gt_b.sum() + 1e-8)
        iou = intersection / (union + 1e-8)
        return float(dice), float(iou)
