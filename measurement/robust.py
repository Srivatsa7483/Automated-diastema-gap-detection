import numpy as np
from typing import Dict, Any, List, Tuple
from .contour import extract_contour_points


def compute_robust_median_distance(
    mask_left: np.ndarray,
    mask_right: np.ndarray,
    num_samples: int = 15
) -> Dict[str, Any]:
    """
    Computes robust multi-point median distance (D_median) across interdental gap.
    Samples N horizontal/perpendicular slices across the contact zone to filter noise.
    """
    points_L = extract_contour_points(mask_left)
    points_R = extract_contour_points(mask_right)

    if len(points_L) == 0 or len(points_R) == 0:
        return {
            "metric": "Robust Multi-Point Median Distance (D_median)",
            "distance_px": 0.0,
            "point_left": (0.0, 0.0),
            "point_right": (0.0, 0.0),
            "sample_distances": [],
            "error": "Empty contour points"
        }

    # Find vertical overlap zone (y_min to y_max)
    y_min_L, y_max_L = np.min(points_L[:, 1]), np.max(points_L[:, 1])
    y_min_R, y_max_R = np.min(points_R[:, 1]), np.max(points_R[:, 1])

    overlap_y_start = max(y_min_L, y_min_R)
    overlap_y_end = min(y_max_L, y_max_R)

    if overlap_y_start >= overlap_y_end:
        overlap_y_start = min(y_min_L, y_min_R)
        overlap_y_end = max(y_max_L, y_max_R)

    # Sample vertical levels
    y_levels = np.linspace(overlap_y_start, overlap_y_end, num_samples + 2)[1:-1]

    distances = []
    pairs = []

    for y in y_levels:
        # Find contour points near this y level
        pts_L_level = points_L[np.abs(points_L[:, 1] - y) < 3.0]
        pts_R_level = points_R[np.abs(points_R[:, 1] - y) < 3.0]

        if len(pts_L_level) > 0 and len(pts_R_level) > 0:
            # Take max_x for left tooth, min_x for right tooth at this height
            pt_L = pts_L_level[np.argmax(pts_L_level[:, 0])]
            pt_R = pts_R_level[np.argmin(pts_R_level[:, 0])]

            d = np.linalg.norm(pt_R - pt_L)
            distances.append(float(d))
            pairs.append((tuple(map(float, pt_L)), tuple(map(float, pt_R))))

    if not distances:
        return {
            "metric": "Robust Multi-Point Median Distance (D_median)",
            "distance_px": 0.0,
            "point_left": (0.0, 0.0),
            "point_right": (0.0, 0.0),
            "sample_distances": []
        }

    median_dist = float(np.median(distances))
    median_idx = int(np.argsort(distances)[len(distances) // 2])
    best_pair = pairs[median_idx]

    return {
        "metric": "Robust Multi-Point Median Distance (D_median)",
        "distance_px": median_dist,
        "point_left": best_pair[0],
        "point_right": best_pair[1],
        "sample_distances": distances,
        "std_dev_px": float(np.std(distances))
    }
