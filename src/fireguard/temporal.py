from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DetectionState(str, Enum):
    CLEAR = "clear"
    CHECKING = "checking"
    ALERT = "alert"


@dataclass(frozen=True)
class TemporalResult:
    state: DetectionState
    should_alert: bool
    positive_duration: float


class TemporalAlert:
    """Confirm persistent detections and rate-limit repeated alerts."""

    def __init__(
        self,
        confirm_seconds: float,
        cooldown_seconds: float,
        max_gap_seconds: float,
        min_positive_frames: int = 8,
    ) -> None:
        self.confirm_seconds = max(0.0, confirm_seconds)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.max_gap_seconds = max(0.0, max_gap_seconds)
        self.min_positive_frames = max(2, min_positive_frames)
        self._positive_frames = 0
        self._positive_since: float | None = None
        self._last_positive: float | None = None
        self._last_alert: float | None = None
        self._previous_now: float | None = None

    def reset_confirmation(self) -> None:
        self._positive_since = None
        self._last_positive = None
        self._positive_frames = 0

    def update(self, detected: bool, now: float) -> TemporalResult:
        if self._previous_now is not None and now < self._previous_now:
            raise ValueError("now must be monotonic")
        self._previous_now = now

        if self._last_positive is not None and now - self._last_positive > self.max_gap_seconds:
            self.reset_confirmation()

        if detected:
            if self._positive_since is None:
                self._positive_since = now
            self._last_positive = now
            self._positive_frames += 1

        if self._positive_since is None or self._last_positive is None:
            return TemporalResult(DetectionState.CLEAR, False, 0.0)

        duration = self._last_positive - self._positive_since
        if duration < self.confirm_seconds or self._positive_frames < self.min_positive_frames:
            return TemporalResult(DetectionState.CHECKING, False, duration)

        should_alert = detected and (
            self._last_alert is None
            or now - self._last_alert >= self.cooldown_seconds
        )
        if should_alert:
            self._last_alert = now
        return TemporalResult(DetectionState.ALERT, should_alert, duration)

