import cv2
import numpy as np
from typing import Dict, Any, List, Tuple


def draw_annotated_results(
    image: np.ndarray,
    mask_left: np.ndarray,
    mask_right: np.ndarray,
    box_left: Tuple[float, float, float, float] = None,
    box_right: Tuple[float, float, float, float] = None,
    measurement_res: Dict[str, Any] = None,
    calibration_res: Dict[str, Any] = None,
    color_left: Tuple[int, int, int] = (255, 140, 0),    # Orange
    color_right: Tuple[int, int, int] = (0, 215, 255),   # Yellow-gold
    line_color: Tuple[int, int, int] = (0, 0, 255)       # Red
) -> np.ndarray:
    """
    Renders diagnostic visualization overlays onto the input dental image.
    """
    canvas = image.copy()
    overlay = image.copy()

    # 1. Overlay translucent masks
    if mask_left is not None:
        mask_L_bool = mask_left > 0
        overlay[mask_L_bool] = color_left

    if mask_right is not None:
        mask_R_bool = mask_right > 0
        overlay[mask_R_bool] = color_right

    # Blend overlay with 40% opacity
    cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0, canvas)

    # 2. Draw sharp contour outlines
    if mask_left is not None:
        contours_L, _ = cv2.findContours((mask_left > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours_L, -1, color_left, 2)

    if mask_right is not None:
        contours_R, _ = cv2.findContours((mask_right > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours_R, -1, color_right, 2)

    # 3. Draw bounding boxes if provided
    if box_left is not None:
        x1, y1, x2, y2 = map(int, box_left)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_left, 2)
        cv2.putText(canvas, "Left Incisor", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_left, 2)

    if box_right is not None:
        x1, y1, x2, y2 = map(int, box_right)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_right, 2)
        cv2.putText(canvas, "Right Incisor", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_right, 2)

    # 4. Draw gap measurement line
    if measurement_res is not None:
        pt_L = tuple(map(int, measurement_res.get("point_left", (0, 0))))
        pt_R = tuple(map(int, measurement_res.get("point_right", (0, 0))))

        if pt_L != (0, 0) and pt_R != (0, 0):
            # Draw line connecting closest points
            cv2.line(canvas, pt_L, pt_R, line_color, 3, cv2.LINE_AA)
            cv2.circle(canvas, pt_L, 5, (0, 255, 0), -1)
            cv2.circle(canvas, pt_R, 5, (0, 255, 0), -1)

            # Measurement text label
            dist_px = measurement_res.get("distance_px", 0.0)
            if calibration_res and calibration_res.get("is_calibrated"):
                dist_mm = calibration_res.get("distance_mm", 0.0)
                text = f"Gap: {dist_mm:.2f} mm ({dist_px:.1f} px)"
            else:
                text = f"Gap: {dist_px:.1f} px (Calib Pending)"

            mid_x = (pt_L[0] + pt_R[0]) // 2
            mid_y = (pt_L[1] + pt_R[1]) // 2 - 12

            # Background text banner
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(canvas, (mid_x - tw // 2 - 4, mid_y - th - 4), (mid_x + tw // 2 + 4, mid_y + 4), (0, 0, 0), -1)
            cv2.putText(canvas, text, (mid_x - tw // 2, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    return canvas
