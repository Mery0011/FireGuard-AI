from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .detector import Detection


class AlertManager:
    def __init__(
        self,
        event_log: Path,
        snapshot_directory: Path,
        save_snapshot: bool,
        audible_bell: bool,
    ) -> None:
        self.event_log = event_log
        self.snapshot_directory = snapshot_directory
        self.save_snapshot = save_snapshot
        self.audible_bell = audible_bell
        self._sound_process: subprocess.Popen[bytes] | None = None

    def _play_sound(self) -> None:
        if sys.platform == "darwin":
            if self._sound_process is not None and self._sound_process.poll() is None:
                return
            try:
                self._sound_process = subprocess.Popen(
                    ["/usr/bin/afplay", "/System/Library/Sounds/Sosumi.aiff"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except OSError:
                pass
        print("\a", end="", file=sys.stderr, flush=True)

    def emit(self, frame: Any, detections: list[Detection]) -> Path | None:
        import cv2

        print("ALERT: fire or smoke confirmed", file=sys.stderr, flush=True)
        if self.audible_bell:
            self._play_sound()

        timestamp = datetime.now(timezone.utc)
        snapshot_path: Path | None = None
        if self.save_snapshot:
            self.snapshot_directory.mkdir(parents=True, exist_ok=True)
            name = timestamp.strftime("fireguard-%Y%m%dT%H%M%S-%fZ.jpg")
            snapshot_path = self.snapshot_directory / name
            if not cv2.imwrite(str(snapshot_path), frame):
                snapshot_path = None

        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "timestamp_utc": timestamp.isoformat(),
            "detections": [asdict(item) for item in detections],
            "snapshot": str(snapshot_path) if snapshot_path else None,
        }
        with self.event_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

        return snapshot_path

