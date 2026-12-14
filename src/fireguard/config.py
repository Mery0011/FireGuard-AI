from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    weights: Path
    confidence: float = 0.60
    iou: float = 0.45
    image_size: int = 640
    device: str = "auto"
    target_labels: tuple[str, ...] = ("fire", "flame", "smoke")


@dataclass(frozen=True)
class OpenCVConfig:
    min_area: int = 600
    hsv_lower: tuple[int, int, int] = (0, 110, 170)
    hsv_upper: tuple[int, int, int] = (38, 255, 255)
    min_warm_pixel_ratio: float = 0.20
    reject_skin_tones: bool = True
    skin_ycrcb_lower: tuple[int, int, int] = (0, 133, 77)
    skin_ycrcb_upper: tuple[int, int, int] = (255, 173, 127)


@dataclass(frozen=True)
class VideoConfig:
    source: int | str = 0
    display: bool = True
    reconnect_attempts: int = 5
    reconnect_delay_seconds: float = 2.0


@dataclass(frozen=True)
class AlertConfig:
    confirm_seconds: float = 3.0
    min_positive_frames: int = 8
    max_detection_gap_seconds: float = 0.40
    cooldown_seconds: float = 10.0
    audible_bell: bool = True
    event_log: Path = Path("events/alerts.jsonl")
    save_snapshot: bool = True
    snapshot_directory: Path = Path("events")


@dataclass(frozen=True)
class AppConfig:
    root: Path
    model: ModelConfig
    opencv: OpenCVConfig = field(default_factory=OpenCVConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _source(value: Any) -> int | str:
    override = os.getenv("FIREGUARD_SOURCE")
    value = override if override not in (None, "") else value
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    root = config_path.parent
    model = raw.get("model", {})
    opencv = raw.get("opencv", {})
    video = raw.get("video", {})
    alert = raw.get("alert", {})

    confidence = float(model.get("confidence", 0.60))
    if not 0.0 < confidence <= 1.0:
        raise ValueError("model.confidence must be in the interval (0, 1]")

    return AppConfig(
        root=root,
        model=ModelConfig(
            weights=_resolve(root, str(model.get("weights", "models/best.pt"))),
            confidence=confidence,
            iou=float(model.get("iou", 0.45)),
            image_size=int(model.get("image_size", 640)),
            device=str(model.get("device", "auto")),
            target_labels=tuple(
                str(label).lower() for label in model.get(
                    "target_labels", ["fire", "flame", "smoke"]
                )
            ),
        ),
        opencv=OpenCVConfig(
            min_area=max(1, int(opencv.get("min_area", 600))),
            hsv_lower=tuple(
                int(value) for value in opencv.get("hsv_lower", [0, 110, 170])
            ),
            hsv_upper=tuple(
                int(value) for value in opencv.get("hsv_upper", [38, 255, 255])
            ),
            min_warm_pixel_ratio=float(opencv.get("min_warm_pixel_ratio", 0.20)),
            reject_skin_tones=bool(opencv.get("reject_skin_tones", True)),
            skin_ycrcb_lower=tuple(
                int(value)
                for value in opencv.get("skin_ycrcb_lower", [0, 133, 77])
            ),
            skin_ycrcb_upper=tuple(
                int(value)
                for value in opencv.get("skin_ycrcb_upper", [255, 173, 127])
            ),
        ),
        video=VideoConfig(
            source=_source(video.get("source", 0)),
            display=bool(video.get("display", True)),
            reconnect_attempts=max(0, int(video.get("reconnect_attempts", 5))),
            reconnect_delay_seconds=max(
                0.0, float(video.get("reconnect_delay_seconds", 2.0))
            ),
        ),
        alert=AlertConfig(
            confirm_seconds=max(0.0, float(alert.get("confirm_seconds", 3.0))),
            min_positive_frames=max(2, int(alert.get("min_positive_frames", 8))),
            max_detection_gap_seconds=max(
                0.0, float(alert.get("max_detection_gap_seconds", 0.40))
            ),
            cooldown_seconds=max(0.0, float(alert.get("cooldown_seconds", 10.0))),
            audible_bell=bool(alert.get("audible_bell", True)),
            event_log=_resolve(root, str(alert.get("event_log", "events/alerts.jsonl"))),
            save_snapshot=bool(alert.get("save_snapshot", True)),
            snapshot_directory=_resolve(
                root, str(alert.get("snapshot_directory", "events"))
            ),
        ),
    )

