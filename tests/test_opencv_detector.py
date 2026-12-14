import unittest

import cv2
import numpy as np

from src.fireguard.opencv_detector import OpenCVFireDetector


class OpenCVFireDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = OpenCVFireDetector(
            min_area=100,
            hsv_lower=(0, 110, 170),
            hsv_upper=(38, 255, 255),
            min_warm_pixel_ratio=0.20,
        )

    def test_finds_large_warm_region(self) -> None:
        hsv = np.zeros((240, 320, 3), dtype=np.uint8)
        hsv[80:180, 120:200] = (20, 240, 240)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        detections = self.detector.predict(frame)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "fire-candidate")

    def test_ignores_dark_frame(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(self.detector.predict(frame), [])

    def test_rejects_warm_skin_tone(self) -> None:
        ycrcb = np.zeros((240, 320, 3), dtype=np.uint8)
        ycrcb[:, :] = (180, 150, 90)
        frame = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        self.assertEqual(self.detector.predict(frame), [])

    def test_skin_filter_can_be_disabled(self) -> None:
        detector = OpenCVFireDetector(
            min_area=100,
            hsv_lower=(0, 110, 170),
            hsv_upper=(38, 255, 255),
            min_warm_pixel_ratio=0.20,
            reject_skin_tones=False,
        )
        ycrcb = np.zeros((240, 320, 3), dtype=np.uint8)
        ycrcb[:, :] = (180, 150, 90)
        frame = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        self.assertEqual(len(detector.predict(frame)), 1)


if __name__ == "__main__":
    unittest.main()
