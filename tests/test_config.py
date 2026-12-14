import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.fireguard.config import load_config


class ConfigTests(unittest.TestCase):
    def test_relative_paths_and_camera_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.yaml"
            config_path.write_text(
                "model:\n  weights: models/custom.pt\nvideo:\n  source: 2\n",
                encoding="utf-8",
            )
            config = load_config(config_path)
            self.assertEqual(config.model.weights, (root / "models/custom.pt").resolve())
            self.assertEqual(config.video.source, 2)

    def test_environment_source_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text("model: {}\n", encoding="utf-8")
            with patch.dict(os.environ, {"FIREGUARD_SOURCE": "rtsp://camera/live"}):
                config = load_config(config_path)
            self.assertEqual(config.video.source, "rtsp://camera/live")

    def test_invalid_confidence_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text("model:\n  confidence: 1.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(config_path)


if __name__ == "__main__":
    unittest.main()

