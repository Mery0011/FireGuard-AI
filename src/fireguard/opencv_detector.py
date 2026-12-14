from __future__ import annotations

from typing import Any

from .detector import Detection


class OpenCVFireDetector:
    """Find flame-like warm regions using OpenCV image processing only.

    This is a visual demo heuristic, not a smoke detector or safety device.
    """

    device = "OpenCV/CPU"

    def __init__(
        self,
        min_area: int,
        hsv_lower: tuple[int, int, int],
        hsv_upper: tuple[int, int, int],
        min_warm_pixel_ratio: float,
        reject_skin_tones: bool = True,
        skin_ycrcb_lower: tuple[int, int, int] = (0, 133, 77),
        skin_ycrcb_upper: tuple[int, int, int] = (255, 173, 127),
    ) -> None:
        self.min_area = min_area
        self.hsv_lower = hsv_lower
        self.hsv_upper = hsv_upper
        self.min_warm_pixel_ratio = min_warm_pixel_ratio
        self.reject_skin_tones = reject_skin_tones
        self.skin_ycrcb_lower = skin_ycrcb_lower
        self.skin_ycrcb_upper = skin_ycrcb_upper

    def predict(self, frame: Any) -> list[Detection]:
        import cv2
        import numpy as np

        blurred = cv2.GaussianBlur(frame, (7, 7), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.array(self.hsv_lower, dtype=np.uint8),
            np.array(self.hsv_upper, dtype=np.uint8),
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        if self.reject_skin_tones:
            # Warm illumination on skin falls inside the broad flame-colour HSV
            # range. Remove the conventional YCrCb skin range before contour
            # extraction. Highly saturated red/yellow flame pixels generally
            # sit outside this chroma window and remain candidates.
            ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
            skin_mask = cv2.inRange(
                ycrcb,
                np.array(self.skin_ycrcb_lower, dtype=np.uint8),
                np.array(self.skin_ycrcb_upper, dtype=np.uint8),
            )
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(skin_mask))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        frame_area = max(1, frame.shape[0] * frame.shape[1])
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            box_area = max(1, width * height)
            warm_ratio = area / box_area
            if warm_ratio < self.min_warm_pixel_ratio:
                continue
            # Candidate strength is a heuristic score, not a learned probability.
            strength = min(1.0, warm_ratio * 0.7 + (area / frame_area) * 3.0)
            detections.append(
                Detection(
                    label="fire-candidate",
                    confidence=strength,
                    xyxy=(x, y, x + width, y + height),
                )
            )
        return detections

