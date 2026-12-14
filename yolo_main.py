"""Optional YOLO monitor; requires requirements-yolo.txt and trained weights."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from src.fireguard.app import run
from src.fireguard.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="FireGuard-AI YOLO monitor")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--source")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.source is not None:
        os.environ["FIREGUARD_SOURCE"] = args.source
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(load_config(args.config), headless=args.headless, detector_kind="yolo")


if __name__ == "__main__":
    main()
