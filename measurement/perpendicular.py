import numpy as np
from typing import Dict, Any, Tuple
from .contour import extract_contour_points


def compute_perpendicular_distance(
    mask_left: np.ndarray,
    mask_right: np.ndarray
) -> Dict[str, Any]:
    """
    Computes the anatomical perpendicular (orthogonal) distance (D_perp)
    between tooth proximal boundaries along the estimated midline axis.
    """
    points_L = extract_contour_points(mask_left)
    points_R = extract_contour_points(mask_right)

    if len(points_L) == 0 or len(points_R) == 0:
        return {
            "metric": "Perpendicular Distance (D_perp)",
            "distance_px": 0.0,
            "point_left": (0.0, 0.0),
            "point_right": (0.0, 0.0),
            "error": "Empty contour points"
        }

    center_L = np.mean(points_L, axis=0)
    center_R = np.mean(points_R, axis=0)

    # Midline orientation vector between centers
    mid_vec = center_R - center_L
    mid_dist = np.linalg.norm(mid_vec)
    if mid_dist == 0:
        unit_mid = np.array([1.0, 0.0])
    else:
        unit_mid = mid_vec / mid_dist

    # Orthogonal axis vector
    unit_ortho = np.array([-unit_mid[1], unit_mid[0]])

    # Midpoint location
    midpoint = (center_L + center_R) / 2.0

    # Project proximal boundary points onto unit_mid direction relative to midpoint
    # Facing points: Left tooth points projecting toward midpoint, Right tooth points projecting toward midpoint
    proj_L = np.dot(points_L - midpoint, unit_mid)
    proj_R = np.dot(points_R - midpoint, unit_mid)

    # Closest points along the central line of sight
    idx_L = np.argmax(proj_L)
    idx_R = np.argmin(proj_R)

    pt_L = points_L[idx_L]
    pt_R = points_R[idx_R]

    # Distance projected strictly along the orthogonal line of sight vector
    perp_dist = abs(np.dot(pt_R - pt_L, unit_mid))

    return {
        "metric": "Perpendicular Distance (D_perp)",
        "distance_px": float(perp_dist),
        "point_left": tuple(map(float, pt_L)),
        "point_right": tuple(map(float, pt_R)),
        "midline_angle_deg": float(np.degrees(np.arctan2(unit_mid[1], unit_mid[0])))
    }
