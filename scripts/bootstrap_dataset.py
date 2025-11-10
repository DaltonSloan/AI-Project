#!/usr/bin/env python
"""
Placeholder script for preparing diagram datasets.

Usage:
    python scripts/bootstrap_dataset.py --source path/to/raw --dest data/raw
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy diagram assets into the project data folder.")
    parser.add_argument("--source", type=Path, required=True, help="Path to raw diagram files.")
    parser.add_argument("--dest", type=Path, default=Path("data/raw"), help="Destination directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)

    for item in args.source.glob("*"):
        if item.is_file():
            shutil.copy(item, args.dest / item.name)

    print(f"Copied assets from {args.source} to {args.dest}")


if __name__ == "__main__":
    main()
