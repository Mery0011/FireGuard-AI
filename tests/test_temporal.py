import unittest

from src.fireguard.temporal import DetectionState, TemporalAlert


class TemporalAlertTests(unittest.TestCase):
    def make_alert(self) -> TemporalAlert:
        return TemporalAlert(
            confirm_seconds=2.0,
            cooldown_seconds=10.0,
            max_gap_seconds=0.5,
            min_positive_frames=5,
        )

    def test_requires_persistent_detection(self) -> None:
        alert = self.make_alert()
        for now in (0, 0.5, 1, 1.5, 1.75):
            self.assertEqual(alert.update(True, now).state, DetectionState.CHECKING)
        result = alert.update(True, 2.0)
        self.assertEqual(result.state, DetectionState.ALERT)
        self.assertTrue(result.should_alert)

    def test_short_dropout_is_tolerated(self) -> None:
        alert = self.make_alert()
        alert.update(True, 0.0)
        self.assertEqual(alert.update(False, 0.3).state, DetectionState.CHECKING)
        for now in (0.5, 1, 1.5):
            alert.update(True, now)
        result = alert.update(True, 2.0)
        self.assertEqual(result.state, DetectionState.ALERT)

    def test_long_dropout_resets_confirmation(self) -> None:
        alert = self.make_alert()
        alert.update(True, 0.0)
        self.assertEqual(alert.update(False, 0.6).state, DetectionState.CLEAR)
        self.assertEqual(alert.update(True, 2.0).state, DetectionState.CHECKING)

    def test_alerts_are_rate_limited(self) -> None:
        alert = self.make_alert()
        for now in (0, 0.5, 1, 1.5):
            alert.update(True, now)
        self.assertTrue(alert.update(True, 2.0).should_alert)
        for step in range(5, 24):
            self.assertFalse(alert.update(True, step / 2).should_alert)
        self.assertTrue(alert.update(True, 12.0).should_alert)

    def test_elapsed_time_cannot_replace_positive_frames(self) -> None:
        alert = TemporalAlert(1.0, 10.0, 1.0, min_positive_frames=4)
        alert.update(True, 0.0)
        self.assertEqual(alert.update(True, 1.0).state, DetectionState.CHECKING)
        self.assertFalse(alert.update(False, 1.25).should_alert)
        self.assertFalse(alert.update(True, 1.5).should_alert)
        self.assertTrue(alert.update(True, 2.0).should_alert)

    def test_missing_frame_does_not_repeat_alert(self) -> None:
        alert = TemporalAlert(0, 0.25, 1.0, min_positive_frames=2)
        alert.update(True, 0.0)
        self.assertTrue(alert.update(True, 0.25).should_alert)
        self.assertFalse(alert.update(False, 0.5).should_alert)
        self.assertTrue(alert.update(True, 0.75).should_alert)

    def test_gap_between_positive_frames_restarts_confirmation(self) -> None:
        alert = TemporalAlert(0, 0, 0.5, min_positive_frames=2)
        alert.update(True, 0.0)
        self.assertEqual(alert.update(True, 1.0).state, DetectionState.CHECKING)
        self.assertTrue(alert.update(True, 1.25).should_alert)

    def test_rejects_non_monotonic_time(self) -> None:
        alert = self.make_alert()
        alert.update(False, 2.0)
        with self.assertRaises(ValueError):
            alert.update(False, 1.0)


if __name__ == "__main__":
    unittest.main()

