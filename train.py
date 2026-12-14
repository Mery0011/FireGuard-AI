from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.fireguard.detector import choose_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO fire/smoke detector")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"))
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="fire-smoke")
    parser.add_argument(
        "--install-best",
        action="store_true",
        help="Copy the resulting best.pt to models/best.pt after training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {args.data}")

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    result = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch,
        device=choose_device(args.device),
        project="runs/fireguard",
        name=args.name,
    )
    save_dir = Path(result.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"Training output: {save_dir}")
    print(f"Best weights: {best}")
    if args.install_best:
        if not best.is_file():
            raise FileNotFoundError(f"Training completed without expected weights: {best}")
        destination = Path("models/best.pt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, destination)
        print(f"Installed trained weights: {destination}")


if __name__ == "__main__":
    main()

