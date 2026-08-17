"""
Evaluation metrics for detection, segmentation, and gap measurement.
"""
import numpy as np
from typing import Dict, List, Any


# ─── DETECTION METRICS ─────────────────────────────────────────────────────────

def compute_iou_box(box_a, box_b) -> float:
    xa = max(box_a[0], box_b[0]); ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2]); yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = (box_a[2]-box_a[0]) * (box_a[3]-box_a[1])
    area_b = (box_b[2]-box_b[0]) * (box_b[3]-box_b[1])
    return inter / (area_a + area_b - inter + 1e-8)


def compute_detection_metrics(
    pred_boxes: List, gt_boxes: List, iou_threshold: float = 0.5
) -> Dict[str, float]:
    tp = fp = fn = 0
    matched_gt = set()
    for pb in pred_boxes:
        best_iou, best_j = 0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = compute_iou_box(pb, gb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_threshold and best_j not in matched_gt:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


# ─── SEGMENTATION METRICS ──────────────────────────────────────────────────────

def compute_segmentation_metrics(
    pred_mask: np.ndarray, gt_mask: np.ndarray
) -> Dict[str, float]:
    pred_b = (pred_mask > 0).astype(bool)
    gt_b = (gt_mask > 0).astype(bool)
    intersection = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    dice = (2.0 * intersection) / (pred_b.sum() + gt_b.sum() + 1e-8)
    iou = intersection / (union + 1e-8)
    precision = intersection / (pred_b.sum() + 1e-8)
    recall = intersection / (gt_b.sum() + 1e-8)
    return {"dice": float(dice), "iou": float(iou), "precision": float(precision), "recall": float(recall)}


# ─── MEASUREMENT METRICS ───────────────────────────────────────────────────────

def compute_measurement_metrics(
    predictions_mm: List[float],
    ground_truth_mm: List[float]
) -> Dict[str, Any]:
    """
    Computes measurement error metrics against available ground-truth cases.
    NOTE: Only 4 ground-truth cases are currently available.
    Do NOT make strong generalization claims from 4 cases.
    """
    assert len(predictions_mm) == len(ground_truth_mm), "Length mismatch."
    abs_errors = [abs(p - g) for p, g in zip(predictions_mm, ground_truth_mm)]
    rel_errors = [abs(p - g) / max(g, 1e-8) * 100 for p, g in zip(predictions_mm, ground_truth_mm)]
    case_results = [
        {"gt_mm": g, "pred_mm": p, "abs_err_mm": ae, "rel_err_pct": re}
        for g, p, ae, re in zip(ground_truth_mm, predictions_mm, abs_errors, rel_errors)
    ]
    return {
        "mae_mm": float(np.mean(abs_errors)),
        "max_abs_err_mm": float(np.max(abs_errors)),
        "mean_rel_err_pct": float(np.mean(rel_errors)),
        "n_cases": len(predictions_mm),
        "case_results": case_results,
        "warning": "Only 4 ground-truth cases available. Results are prototype-level only."
    }
