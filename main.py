from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.fireguard.app import run
from src.fireguard.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FireGuard-AI live monitor")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--source",
        help="Override video source: camera index, video file, or RTSP URL",
    )
    parser.add_argument("--headless", action="store_true", help="Do not open a window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source is not None:
        import os

        os.environ["FIREGUARD_SOURCE"] = args.source
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(load_config(args.config), headless=args.headless)


if __name__ == "__main__":
    main()

