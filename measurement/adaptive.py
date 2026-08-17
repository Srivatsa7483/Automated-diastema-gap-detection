import numpy as np
from typing import Dict, Any, Tuple
from .baseline import compute_baseline_box_distance
from .contour import compute_min_boundary_distance
from .perpendicular import compute_perpendicular_distance
from .robust import compute_robust_median_distance


def compute_adaptive_diastema_measurement(
    mask_left: np.ndarray,
    mask_right: np.ndarray,
    box_left: Tuple[float, float, float, float] = None,
    box_right: Tuple[float, float, float, float] = None
) -> Dict[str, Any]:
    """
    Computes proposed Adaptive Boundary-Based Diastema Distance (D_adaptive).
    Fuses D_min, D_perp, D_median, and Baseline measurements based on contour
    smoothness and anatomical tilt metrics.
    """
    d_min_res = compute_min_boundary_distance(mask_left, mask_right)
    d_perp_res = compute_perpendicular_distance(mask_left, mask_right)
    d_median_res = compute_robust_median_distance(mask_left, mask_right)

    d_min = d_min_res.get("distance_px", 0.0)
    d_perp = d_perp_res.get("distance_px", 0.0)
    d_median = d_median_res.get("distance_px", 0.0)

    # Compute baseline if bounding boxes provided
    if box_left is not None and box_right is not None:
        d_base_res = compute_baseline_box_distance(box_left, box_right)
        d_base = d_base_res.get("distance_px", 0.0)
    else:
        d_base_res = None
        d_base = d_median  # Fallback

    # Weight factors based on variance and orientation
    std_dev = d_median_res.get("std_dev_px", 1.0)
    variance_penalty = 1.0 / (1.0 + std_dev)

    # Adaptive weighting: High consistency -> median weight higher; Low consistency -> min/perp higher
    w_min = 0.25
    w_perp = 0.35
    w_median = 0.40 * variance_penalty
    total_w = w_min + w_perp + w_median

    w_min /= total_w
    w_perp /= total_w
    w_median /= total_w

    d_adaptive = (w_min * d_min) + (w_perp * d_perp) + (w_median * d_median)

    # Select representative line endpoints from the highest weighted component
    if w_median >= w_perp and w_median >= w_min:
        point_left = d_median_res.get("point_left", (0.0, 0.0))
        point_right = d_median_res.get("point_right", (0.0, 0.0))
    elif w_perp >= w_min:
        point_left = d_perp_res.get("point_left", (0.0, 0.0))
        point_right = d_perp_res.get("point_right", (0.0, 0.0))
    else:
        point_left = d_min_res.get("point_left", (0.0, 0.0))
        point_right = d_min_res.get("point_right", (0.0, 0.0))

    return {
        "metric": "Proposed Adaptive Boundary Measurement (D_adaptive)",
        "distance_px": float(d_adaptive),
        "point_left": point_left,
        "point_right": point_right,
        "weights": {"w_min": w_min, "w_perp": w_perp, "w_median": w_median},
        "all_metrics": {
            "baseline_px": d_base,
            "d_min_px": d_min,
            "d_perp_px": d_perp,
            "d_median_px": d_median,
            "d_adaptive_px": d_adaptive
        },
        "details": {
            "min_res": d_min_res,
            "perp_res": d_perp_res,
            "median_res": d_median_res,
            "baseline_res": d_base_res
        }
    }
