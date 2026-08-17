import cv2
import numpy as np
from scipy.spatial.distance import cdist
from typing import Tuple, Dict, Any, List


def extract_contour_points(mask: np.ndarray) -> np.ndarray:
    """
    Extracts the outer boundary (x, y) coordinates from a binary tooth mask.
    """
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float32)

    # Take the largest contour by area
    largest_contour = max(contours, key=cv2.contourArea)
    points = largest_contour.squeeze(axis=1).astype(np.float32)
    return points


def compute_min_boundary_distance(
    mask_left: np.ndarray,
    mask_right: np.ndarray
) -> Dict[str, Any]:
    """
    Finds the absolute minimum Euclidean boundary-to-boundary distance (D_min)
    between two segmented tooth contours.
    """
    points_L = extract_contour_points(mask_left)
    points_R = extract_contour_points(mask_right)

    if len(points_L) == 0 or len(points_R) == 0:
        return {
            "metric": "Minimum Boundary Distance (D_min)",
            "distance_px": 0.0,
            "point_left": (0.0, 0.0),
            "point_right": (0.0, 0.0),
            "error": "Empty contour points"
        }

    # Filter proximal boundary points (facing the inner gap)
    # Right-most points of Left tooth, Left-most points of Right tooth
    center_L_x = np.mean(points_L[:, 0])
    center_R_x = np.mean(points_R[:, 0])

    proximal_L = points_L[points_L[:, 0] >= center_L_x]
    proximal_R = points_R[points_R[:, 0] <= center_R_x]

    if len(proximal_L) == 0:
        proximal_L = points_L
    if len(proximal_R) == 0:
        proximal_R = points_R

    # Compute pairwise Euclidean distance matrix
    dists = cdist(proximal_L, proximal_R, metric="euclidean")
    min_idx = np.unravel_index(np.argmin(dists), dists.shape)

    best_L = tuple(map(float, proximal_L[min_idx[0]]))
    best_R = tuple(map(float, proximal_R[min_idx[1]]))
    min_dist = float(dists[min_idx])

    return {
        "metric": "Minimum Boundary Distance (D_min)",
        "distance_px": min_dist,
        "point_left": best_L,
        "point_right": best_R
    }
