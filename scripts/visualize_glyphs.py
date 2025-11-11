#!/usr/bin/env python
"""
Visualize glyph detections (generators, motors, etc.) over a diagram image.

Example:
    python scripts/visualize_glyphs.py --image data/One-Line-Sample.png --output outputs/one-line-glyphs.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ai_project import config
from ai_project.vision.glyph_detection import GlyphDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw glyph detection bounding boxes.")
    parser.add_argument("--image", type=Path, required=True, help="Diagram image path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/glyph_overlay.png"),
        help="Where to save the overlay image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read diagram image: {args.image}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cfg = config.load_runtime_config()
    detector = GlyphDetector(cfg)
    detections = detector.detect(gray)

    for detection in detections:
        x1, y1, x2, y2 = detection.bounding_box
        label = f"{detection.label} ({detection.confidence:.2f})"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, max(0, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), image)
    print(f"Saved glyph overlay to {args.output} (detections: {len(detections)}).")


if __name__ == "__main__":
    main()
