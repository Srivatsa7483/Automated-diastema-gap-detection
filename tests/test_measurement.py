import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from measurement import (
    compute_baseline_box_distance,
    compute_min_boundary_distance,
    compute_perpendicular_distance,
    compute_robust_median_distance,
    compute_adaptive_diastema_measurement
)
from calibration import PixelToMMCalibrator


def create_synthetic_tooth_masks(
    img_size=(200, 200),
    gap_px=30,
    width=40,
    height=80,
    top_y=60
):
    """
    Creates synthetic left and right tooth binary masks separated by an exact gap in pixels.
    Left tooth box:  x from 20 to 20+width (20 to 60)
    Gap:             30 pixels (x from 60 to 90)
    Right tooth box: x from 90 to 90+width (90 to 130)
    """
    mask_left = np.zeros(img_size, dtype=np.uint8)
    mask_right = np.zeros(img_size, dtype=np.uint8)

    x1_L = 20
    x2_L = x1_L + width
    x1_R = x2_L + gap_px
    x2_R = x1_R + width

    mask_left[top_y:top_y + height, x1_L:x2_L] = 255
    mask_right[top_y:top_y + height, x1_R:x2_R] = 255

    box_L = (float(x1_L), float(top_y), float(x2_L), float(top_y + height))
    box_R = (float(x1_R), float(top_y), float(x2_R), float(top_y + height))

    return mask_left, mask_right, box_L, box_R, float(gap_px)


def test_baseline_distance():
    _, _, box_L, box_R, expected_gap = create_synthetic_tooth_masks(gap_px=25)
    res = compute_baseline_box_distance(box_L, box_R)
    print(f"\n[Test Baseline] Measured: {res['distance_px']} px | Expected: {expected_gap} px")
    assert abs(res["distance_px"] - expected_gap) <= 1.0


def test_min_boundary_distance():
    mask_L, mask_R, _, _, expected_gap = create_synthetic_tooth_masks(gap_px=30)
    res = compute_min_boundary_distance(mask_L, mask_R)
    print(f"[Test Min Boundary] Measured: {res['distance_px']:.2f} px | Expected: {expected_gap} px")
    assert abs(res["distance_px"] - expected_gap) <= 1.5


def test_perpendicular_distance():
    mask_L, mask_R, _, _, expected_gap = create_synthetic_tooth_masks(gap_px=35)
    res = compute_perpendicular_distance(mask_L, mask_R)
    print(f"[Test Perpendicular] Measured: {res['distance_px']:.2f} px | Expected: {expected_gap} px")
    assert abs(res["distance_px"] - expected_gap) <= 2.0


def test_robust_median_distance():
    mask_L, mask_R, _, _, expected_gap = create_synthetic_tooth_masks(gap_px=40)
    res = compute_robust_median_distance(mask_L, mask_R)
    print(f"[Test Robust Median] Measured: {res['distance_px']:.2f} px | Expected: {expected_gap} px")
    assert abs(res["distance_px"] - expected_gap) <= 2.0


def test_adaptive_distance_and_calibration():
    mask_L, mask_R, box_L, box_R, expected_gap = create_synthetic_tooth_masks(gap_px=50)
    res = compute_adaptive_diastema_measurement(mask_L, mask_R, box_L, box_R)

    calibrator = PixelToMMCalibrator(scale_mm_per_px=0.05)  # 1 px = 0.05 mm -> 50 px = 2.5 mm
    calib_res = calibrator.convert_px_to_mm(res["distance_px"])

    print(f"[Test Adaptive] Measured: {res['distance_px']:.2f} px | MM: {calib_res['distance_mm']:.2f} mm | Class: {calib_res['severity_class']}")
    assert abs(res["distance_px"] - expected_gap) <= 2.0
    assert abs(calib_res["distance_mm"] - 2.5) <= 0.15


if __name__ == "__main__":
    print("Running Measurement Engine Verification Tests...")
    test_baseline_distance()
    test_min_boundary_distance()
    test_perpendicular_distance()
    test_robust_median_distance()
    test_adaptive_distance_and_calibration()
    print("\n[SUCCESS] All Measurement Engine Unit Tests Passed Successfully!")
