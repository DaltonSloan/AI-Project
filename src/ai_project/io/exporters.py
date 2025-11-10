"""Export utilities for diagram graphs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from typing import Sequence

from ai_project.graph.graph_builder import DiagramGraph
from ai_project.vision.text_recognition import TextAnnotation
from ai_project.vision.glyph_detection import GlyphDetection


class DiagramExporter:
    """Serialize diagram graphs to disk."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        self.cfg = runtime_config

    def save(
        self,
        diagram_graph: DiagramGraph,
        export_dir: Path,
        stem: str,
        text_annotations: Sequence[TextAnnotation] | None = None,
        glyph_detections: Sequence[GlyphDetection] | None = None,
    ) -> Path:
        export_dir.mkdir(parents=True, exist_ok=True)
        export_path = export_dir / f"{stem}_graph.json"
        payload = diagram_graph.to_dict()
        if text_annotations:
            payload["text_annotations"] = [
                {
                    "text": annotation.text,
                    "bounding_box": annotation.bounding_box,
                    "confidence": annotation.confidence,
                }
                for annotation in text_annotations
            ]
        if glyph_detections:
            payload["glyph_detections"] = [
                {
                    "label": glyph.label,
                    "bounding_box": glyph.bounding_box,
                    "confidence": glyph.confidence,
                    "metadata": glyph.metadata,
                }
                for glyph in glyph_detections
            ]

        with export_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
        return export_path
