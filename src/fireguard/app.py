from __future__ import annotations

import logging
import time
from typing import Any

from .alerts import AlertManager
from .config import AppConfig
from .detector import Detection, FireSmokeDetector
from .opencv_detector import OpenCVFireDetector
from .temporal import DetectionState, TemporalAlert

LOGGER = logging.getLogger(__name__)


def _open_capture(source: int | str) -> Any:
    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video source: {source!r}")
    return capture


def _draw(frame: Any, detections: list[Detection], state: DetectionState) -> None:
    import cv2

    for item in detections:
        x1, y1, x2, y2 = item.xyxy
        color = (0, 165, 255) if item.label == "smoke" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{item.label.upper()} {item.confidence:.1%}",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
        )

    status = {
        DetectionState.CLEAR: ("CLEAR", (0, 200, 0)),
        DetectionState.CHECKING: ("CHECKING POSSIBLE FIRE / SMOKE", (0, 165, 255)),
        DetectionState.ALERT: ("ALERT: FIRE / SMOKE CONFIRMED", (0, 0, 255)),
    }[state]
    cv2.putText(
        frame, status[0], (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status[1], 2
    )


def run(
    config: AppConfig,
    headless: bool | None = None,
    detector_kind: str = "opencv",
) -> None:
    import cv2

    display = config.video.display if headless is None else not headless
    if detector_kind == "opencv":
        detector = OpenCVFireDetector(
            min_area=config.opencv.min_area,
            hsv_lower=config.opencv.hsv_lower,
            hsv_upper=config.opencv.hsv_upper,
            min_warm_pixel_ratio=config.opencv.min_warm_pixel_ratio,
            reject_skin_tones=config.opencv.reject_skin_tones,
            skin_ycrcb_lower=config.opencv.skin_ycrcb_lower,
            skin_ycrcb_upper=config.opencv.skin_ycrcb_upper,
        )
    elif detector_kind == "yolo":
        detector = FireSmokeDetector(
            weights=config.model.weights,
            confidence=config.model.confidence,
            iou=config.model.iou,
            image_size=config.model.image_size,
            device=config.model.device,
            target_labels=config.model.target_labels,
        )
    else:
        raise ValueError(f"Unsupported detector kind: {detector_kind}")
    temporal = TemporalAlert(
        confirm_seconds=config.alert.confirm_seconds,
        cooldown_seconds=config.alert.cooldown_seconds,
        max_gap_seconds=config.alert.max_detection_gap_seconds,
        min_positive_frames=config.alert.min_positive_frames,
    )
    alerts = AlertManager(
        event_log=config.alert.event_log,
        snapshot_directory=config.alert.snapshot_directory,
        save_snapshot=config.alert.save_snapshot,
        audible_bell=config.alert.audible_bell,
    )

    capture = _open_capture(config.video.source)
    failures = 0
    LOGGER.info("Monitoring %r on %s", config.video.source, detector.device)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                temporal.reset_confirmation()
                capture.release()
                if failures >= config.video.reconnect_attempts:
                    raise RuntimeError("Video stream was lost and reconnect attempts failed")
                failures += 1
                LOGGER.warning(
                    "Video read failed; reconnecting (%d/%d)",
                    failures,
                    config.video.reconnect_attempts,
                )
                time.sleep(config.video.reconnect_delay_seconds)
                try:
                    capture = _open_capture(config.video.source)
                except RuntimeError:
                    continue
                continue

            failures = 0
            detections = detector.predict(frame)
            result = temporal.update(bool(detections), time.monotonic())
            _draw(frame, detections, result.state)
            if result.should_alert:
                alerts.emit(frame, detections)

            if display:
                cv2.imshow("FireGuard-AI", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        capture.release()
        if display:
            cv2.destroyAllWindows()

