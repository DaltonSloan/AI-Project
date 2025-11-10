from ai_project import get_version
from ai_project.pipelines.diagram_pipeline import DiagramPipeline


def test_version_string():
    version = get_version()
    assert isinstance(version, str)
    assert version  # non-empty


def test_pipeline_init(monkeypatch):
    class DummyDetector:
        def __init__(self, cfg): ...
        def predict(self, path): return []

    class DummyTracer:
        def __init__(self, cfg): ...
        def trace(self, path, detections): return []

    class DummyGraphBuilder:
        def __init__(self, cfg): ...
        def build(self, detections, wires):
            class DummyGraph:
                def to_dict(self):
                    return {}

            return DummyGraph()

    class DummyTextRecognizer:
        def __init__(self, cfg): ...
        def extract(self, image_path):
            return []

    class DummyGlyphDetector:
        def __init__(self, cfg): ...
        def detect(self, image_path):
            return []

    class DummyExporter:
        def __init__(self, cfg):
            self.latest_payload = None

        def save(self, graph, export_dir, stem, text_annotations, glyph_detections):
            return export_dir / "dummy.json"

    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.ComponentDetector", DummyDetector)
    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.LineTracer", DummyTracer)
    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.GraphBuilder", DummyGraphBuilder)
    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.DiagramTextRecognizer", DummyTextRecognizer)
    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.GlyphDetector", DummyGlyphDetector)
    monkeypatch.setattr("ai_project.pipelines.diagram_pipeline.DiagramExporter", DummyExporter)

    pipeline = DiagramPipeline()
    export_path = pipeline.run("image.png")
    assert export_path.name == "dummy.json"
