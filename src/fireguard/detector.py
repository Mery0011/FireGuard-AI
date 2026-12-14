from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


def choose_device(requested: str = "auto") -> str:
    if requested.lower() != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FireSmokeDetector:
    def __init__(
        self,
        weights: Path,
        confidence: float,
        iou: float,
        image_size: int,
        device: str,
        target_labels: tuple[str, ...],
    ) -> None:
        if not weights.is_file():
            raise FileNotFoundError(
                f"Trained weights were not found at {weights}. "
                "Train a fire/smoke model first; see README.md."
            )
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.device = choose_device(device)
        self.target_labels = set(target_labels)

    def predict(self, frame: Any) -> list[Detection]:
        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(self.model.names[class_id]).lower()
                if label not in self.target_labels:
                    continue
                x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        label=label,
                        confidence=float(box.conf.item()),
                        xyxy=(x1, y1, x2, y2),
                    )
                )
        return detections

