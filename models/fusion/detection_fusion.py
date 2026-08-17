"""
Detection Fusion Module.
Merges bounding box predictions from YOLO11 and RT-DETR.
Fusion strategy is configurable — must be experimentally validated.
"""
from typing import List, Tuple, Dict, Any
import numpy as np


class DetectionFusion:
    """
    Fuses tooth bounding boxes from multiple detectors.
    
    Supported strategies (configurable):
      confidence_weighted_nms  — Weighted NMS by model confidence
      wbf                      — Weighted Box Fusion (Solovyev et al., 2021)
    
    NOTE: Do not claim either strategy is novel without experimental comparison.
    The novelty comes from the overall pipeline design and measurement strategy.
    """

    def __init__(self, strategy: str = "confidence_weighted_nms",
                 iou_threshold: float = 0.5, score_threshold: float = 0.3):
        self.strategy = strategy
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold

    def fuse(
        self,
        all_boxes: List[List[Tuple]],
        all_scores: List[List[float]],
        model_weights: List[float] = None
    ) -> Dict[str, Any]:
        """
        Fuse bounding boxes from multiple detectors.

        Args:
            all_boxes   : List of box lists per model [(x1,y1,x2,y2), ...]
            all_scores  : List of confidence score lists per model
            model_weights: Per-model trust weights (default: equal)

        Returns:
            Dict with 'fused_boxes', 'fused_scores', 'strategy'
        """
        n_models = len(all_boxes)
        model_weights = model_weights or [1.0 / n_models] * n_models

        # Flatten all boxes with weighted scores
        flat_boxes, flat_scores = [], []
        for boxes, scores, w in zip(all_boxes, all_scores, model_weights):
            for box, score in zip(boxes, scores):
                flat_boxes.append(box)
                flat_scores.append(score * w)

        if not flat_boxes:
            return {"fused_boxes": [], "fused_scores": [], "strategy": self.strategy}

        # Filter by score threshold
        filtered = [(b, s) for b, s in zip(flat_boxes, flat_scores) if s >= self.score_threshold]
        if not filtered:
            return {"fused_boxes": [], "fused_scores": [], "strategy": self.strategy}

        boxes_arr = np.array([f[0] for f in filtered], dtype=np.float32)
        scores_arr = np.array([f[1] for f in filtered], dtype=np.float32)

        if self.strategy == "confidence_weighted_nms":
            kept = self._weighted_nms(boxes_arr, scores_arr)
            fused_boxes = [tuple(boxes_arr[i]) for i in kept]
            fused_scores = [float(scores_arr[i]) for i in kept]

        elif self.strategy == "wbf":
            fused_boxes, fused_scores = self._weighted_box_fusion(boxes_arr, scores_arr)

        else:
            fused_boxes = [tuple(b) for b in boxes_arr]
            fused_scores = list(scores_arr)

        # Sort by score descending
        order = np.argsort(fused_scores)[::-1]
        fused_boxes = [fused_boxes[i] for i in order]
        fused_scores = [fused_scores[i] for i in order]

        return {"fused_boxes": fused_boxes, "fused_scores": fused_scores,
                "strategy": self.strategy, "n_before": len(flat_boxes), "n_after": len(fused_boxes)}

    def _iou(self, box_a: np.ndarray, box_b: np.ndarray) -> float:
        xa = max(box_a[0], box_b[0])
        ya = max(box_a[1], box_b[1])
        xb = min(box_a[2], box_b[2])
        yb = min(box_a[3], box_b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter + 1e-8
        return float(inter / union)

    def _weighted_nms(self, boxes: np.ndarray, scores: np.ndarray) -> List[int]:
        order = np.argsort(scores)[::-1]
        kept = []
        suppressed = set()
        for i in order:
            if i in suppressed:
                continue
            kept.append(int(i))
            for j in order:
                if j != i and j not in suppressed:
                    if self._iou(boxes[i], boxes[j]) >= self.iou_threshold:
                        suppressed.add(j)
        return kept

    def _weighted_box_fusion(self, boxes: np.ndarray, scores: np.ndarray):
        """Simplified WBF: cluster overlapping boxes and compute score-weighted centroid."""
        clusters = []
        used = set()
        for i in range(len(boxes)):
            if i in used:
                continue
            cluster_boxes = [boxes[i]]
            cluster_scores = [scores[i]]
            used.add(i)
            for j in range(i + 1, len(boxes)):
                if j not in used and self._iou(boxes[i], boxes[j]) >= self.iou_threshold:
                    cluster_boxes.append(boxes[j])
                    cluster_scores.append(scores[j])
                    used.add(j)
            w = np.array(cluster_scores) / (sum(cluster_scores) + 1e-8)
            fused_box = np.average(cluster_boxes, axis=0, weights=w)
            clusters.append((tuple(fused_box.tolist()), float(max(cluster_scores))))
        fused_boxes = [c[0] for c in clusters]
        fused_scores = [c[1] for c in clusters]
        return fused_boxes, fused_scores
