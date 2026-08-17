from typing import Dict, Any


class PixelToMMCalibrator:
    """
    Handles physical scale calibration for converting image distances in pixels
    to physical distances in millimeters (mm).
    """

    def __init__(self, scale_mm_per_px: float = None):
        """
        Args:
            scale_mm_per_px: Known scale factor (mm / pixel).
        """
        self.scale_mm_per_px = scale_mm_per_px

    def set_scale_from_reference(
        self,
        reference_pixel_length: float,
        reference_physical_mm: float
    ) -> float:
        """
        Calculates scale factor from a known reference object in the image.
        Example: Reference incisor crown width = 8.5 mm.
        """
        if reference_pixel_length <= 0:
            raise ValueError("Reference pixel length must be positive.")
        self.scale_mm_per_px = reference_physical_mm / reference_pixel_length
        return self.scale_mm_per_px

    def convert_px_to_mm(self, distance_px: float) -> Dict[str, Any]:
        """
        Converts pixel distance to mm. Returns result with status flag.
        """
        if self.scale_mm_per_px is None or self.scale_mm_per_px <= 0:
            return {
                "distance_px": float(distance_px),
                "distance_mm": None,
                "is_calibrated": False,
                "note": "Calibration pending (scale_mm_per_px not set)"
            }

        dist_mm = float(distance_px * self.scale_mm_per_px)
        return {
            "distance_px": float(distance_px),
            "distance_mm": dist_mm,
            "scale_mm_per_px": self.scale_mm_per_px,
            "is_calibrated": True,
            "severity_class": self.classify_severity(dist_mm)
        }

    @staticmethod
    def classify_severity(distance_mm: float) -> str:
        """
        Classifies diastema severity according to orthodontic standards:
        - None / Closed: < 0.5 mm
        - Mild: 0.5 mm - 1.5 mm
        - Moderate: 1.5 mm - 2.5 mm
        - Severe: > 2.5 mm
        """
        if distance_mm < 0.5:
            return "Closed / No Diastema (< 0.5 mm)"
        elif distance_mm <= 1.5:
            return "Mild Diastema (0.5 - 1.5 mm)"
        elif distance_mm <= 2.5:
            return "Moderate Diastema (1.5 - 2.5 mm)"
        else:
            return "Severe Diastema (> 2.5 mm)"
