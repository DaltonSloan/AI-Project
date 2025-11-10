#!/usr/bin/env python
"""
Visualize both line tracing results and OCR annotations on a diagram.

Example:
    python scripts/visualize_diagram_analysis.py \
        --image data/One-Line-Sample.png \
        --output outputs/one-line-analysis.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ai_project import config
from ai_project.vision.line_tracing import LineTracer
from ai_project.vision.text_recognition import DiagramTextRecognizer, TextAnnotation
from ai_project.vision.glyph_detection import GlyphDetector, GlyphDetection
from ai_project.vision.detector import DetectionResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay line tracing and OCR on a diagram image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to diagram image.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diagram-analysis.png"),
        help="Overlay image output path.",
    )
    return parser.parse_args()


def draw_lines(image, segments):
    for segment in segments:
        cv2.line(
            image,
            segment.start,
            segment.end,
            color=(0, 0, 255),
            thickness=2,
        )


def draw_text(image, annotations: list[TextAnnotation]):
    for annotation in annotations:
        x1, y1, x2, y2 = annotation.bounding_box
        label = f"{annotation.text} ({annotation.confidence:.2f})"
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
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


def draw_glyphs(image, glyphs: list[GlyphDetection]):
    for glyph in glyphs:
        x1, y1, x2, y2 = glyph.bounding_box
        label = f"{glyph.label} ({glyph.confidence:.2f})"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image,
            label,
            (x1, y2 + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 128, 0),
            1,
            cv2.LINE_AA,
        )


def main() -> None:
    args = parse_args()
    cfg = config.load_runtime_config()

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Unable to read diagram image: {args.image}")

    tracer = LineTracer(cfg)
    recognizer = DiagramTextRecognizer(cfg)
    glyph_detector = GlyphDetector(cfg)

    empty_detections = DetectionResult(boxes=[], labels=[], scores=[])
    segments = tracer.trace(args.image, empty_detections)
    annotations = recognizer.extract(args.image)
    glyphs = glyph_detector.detect(args.image)

    overlay = image.copy()
    draw_lines(overlay, segments)
    draw_text(overlay, annotations)
    draw_glyphs(overlay, glyphs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), overlay)
    print(
        f"Saved combined analysis to {args.output} "
        f"(lines: {len(segments)}, text annotations: {len(annotations)}, glyphs: {len(glyphs)})."
    )


if __name__ == "__main__":
    main()
