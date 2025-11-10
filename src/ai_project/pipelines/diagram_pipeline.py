"""High-level orchestration for diagram ingestion -> graph export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

from ai_project import config
from ai_project.vision.detector import ComponentDetector
from ai_project.vision.glyph_detection import GlyphDetector
from ai_project.vision.line_tracing import LineTracer
from ai_project.vision.text_recognition import DiagramTextRecognizer
from ai_project.graph.graph_builder import GraphBuilder
from ai_project.io.exporters import DiagramExporter


class DiagramPipeline:
    """Process an electrical diagram through detection, tracing, and export."""

    def __init__(self, runtime_config: Dict[str, Any] | None = None) -> None:
        cfg = runtime_config or config.load_runtime_config()
        self.paths = cfg["paths"]
        self.detector = ComponentDetector(cfg)
        self.line_tracer = LineTracer(cfg)
        self.graph_builder = GraphBuilder(cfg)
        self.text_recognizer = DiagramTextRecognizer(cfg)
        self.glyph_detector = GlyphDetector(cfg)
        self.exporter = DiagramExporter(cfg)

    def run(self, image_path: Path, export_dir: Path | None = None) -> Path:
        image_path = Path(image_path)
        export_dir = export_dir or self.paths.models

        detections = self.detector.predict(image_path)
        lines = self.line_tracer.trace(image_path, detections)
        graph = self.graph_builder.build(detections, lines)
        text_annotations = self.text_recognizer.extract(image_path)
        glyphs = self.glyph_detector.detect(image_path)
        export_path = self.exporter.save(
            graph,
            export_dir,
            image_path.stem,
            text_annotations=text_annotations,
            glyph_detections=glyphs,
        )
        return export_path
