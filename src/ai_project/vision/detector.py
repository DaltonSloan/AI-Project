"""Wrapper around object-detection models for diagram components."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from ultralytics import YOLO
except ModuleNotFoundError:  # pragma: no cover - dependency optional during setup
    YOLO = None  # type: ignore


Detection = Dict[str, Any]


@dataclass
class DetectionResult:
    boxes: List[Tuple[float, float, float, float]]
    labels: List[str]
    scores: List[float]


class ComponentDetector:
    """Run inference with YOLOv8 (or a drop-in replacement)."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        self.cfg = runtime_config
        self.model_name = runtime_config.get("default_model", "yolov8n.pt")
        self.confidence_threshold = runtime_config.get("confidence_threshold", 0.25)
        self._model = self._load_model()

    def _load_model(self):
        if YOLO is None:
            raise ImportError(
                "ultralytics is required for ComponentDetector. Install it via `pip install ultralytics`."
            )

        model_path = Path(self.model_name)
        if not model_path.exists():
            return YOLO(self.model_name)
        return YOLO(model_path)

    def predict(self, image_path: Path) -> DetectionResult:
        predictions = self._model(image_path)
        results = predictions[0]

        boxes: List[Tuple[float, float, float, float]] = results.boxes.xyxy.cpu().tolist()
        labels = [self._model.names[int(cls)] for cls in results.boxes.cls]
        scores = results.boxes.conf.cpu().tolist()

        filtered = [
            (box, label, score)
            for box, label, score in zip(boxes, labels, scores)
            if score >= self.confidence_threshold
        ]

        if not filtered:
            return DetectionResult([], [], [])

        filtered_boxes, filtered_labels, filtered_scores = zip(*filtered)
        return DetectionResult(list(filtered_boxes), list(filtered_labels), list(filtered_scores))
