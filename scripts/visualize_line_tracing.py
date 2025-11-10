#!/usr/bin/env python
"""
Visualize the current line-tracing pipeline on a diagram image.

Example:
    python scripts/visualize_line_tracing.py \
        --image data/One-Line-Sample.png \
        --output outputs/one-line-overlay.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ai_project import config
from ai_project.vision.detector import DetectionResult
from ai_project.vision.line_tracing import LineTracer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay traced lines on a diagram image.")
    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Path to the diagram image (PNG/JPG).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/line_tracing_overlay.png"),
        help="Destination for the overlay image.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config.load_runtime_config()
    tracer = LineTracer(cfg)

    # Placeholder detections until the detection model is wired in.
    empty_detections = DetectionResult(boxes=[], labels=[], scores=[])
    segments = tracer.trace(args.image, empty_detections)

    color_image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if color_image is None:
        raise FileNotFoundError(f"Unable to read diagram image: {args.image}")

    for segment in segments:
        cv2.line(
            color_image,
            segment.start,
            segment.end,
            color=(0, 0, 255),
            thickness=2,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), color_image)
    print(f"Saved line overlay to {args.output} (segments detected: {len(segments)}).")


if __name__ == "__main__":
    main()
