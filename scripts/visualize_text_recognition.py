#!/usr/bin/env python
"""
Render OCR bounding boxes on top of a diagram.

Example:
    python scripts/visualize_text_recognition.py \
        --image data/One-Line-Sample.png \
        --output outputs/one-line-text.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ai_project import config
from ai_project.vision.text_recognition import DiagramTextRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay OCR results onto a diagram image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to the diagram image.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/text_overlay.png"),
        help="Where to save the visualization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = config.load_runtime_config()
    recognizer = DiagramTextRecognizer(cfg)
    annotations = recognizer.extract(args.image)

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read diagram image: {args.image}")

    for annotation in annotations:
        x1, y1, x2, y2 = annotation.bounding_box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{annotation.text} ({annotation.confidence:.2f})"
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), image)
    print(f"Saved OCR overlay to {args.output} (annotations: {len(annotations)}).")


if __name__ == "__main__":
    main()
