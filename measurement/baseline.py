from typing import Tuple, Dict, Any


def compute_baseline_box_distance(
    box_left: Tuple[float, float, float, float],
    box_right: Tuple[float, float, float, float]
) -> Dict[str, Any]:
    """
    Computes baseline diastema measurement using bounding box extremities:
    Gap = x_min_right - x_max_left.
    
    Args:
        box_left: (x1, y1, x2, y2) for the left tooth.
        box_right: (x1, y1, x2, y2) for the right tooth.
        
    Returns:
        Dictionary containing distance in pixels, key endpoints, and metric name.
    """
    x1_L, y1_L, x2_L, y2_L = box_left
    x1_R, y1_R, x2_R, y2_R = box_right

    # Ensure box_left is indeed the left box horizontally
    if x1_L > x1_R:
        box_left, box_right = box_right, box_left
        x1_L, y1_L, x2_L, y2_L = box_left
        x1_R, y1_R, x2_R, y2_R = box_right

    gap_pixels = max(0.0, x1_R - x2_L)
    
    # Representative midpoint line along vertical overlap zone
    y_start = max(y1_L, y1_R)
    y_end = min(y2_L, y2_R)
    y_mid = (y_start + y_end) / 2.0 if y_start < y_end else (y1_L + y2_L) / 2.0

    point_L = (float(x2_L), float(y_mid))
    point_R = (float(x1_R), float(y_mid))

    return {
        "metric": "Baseline Box Subtraction (x2 - x1)",
        "distance_px": float(gap_pixels),
        "point_left": point_L,
        "point_right": point_R
    }
