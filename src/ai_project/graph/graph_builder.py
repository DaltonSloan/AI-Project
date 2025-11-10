"""Convert detections and line segments into a graph representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import networkx as nx

from ai_project.vision.detector import DetectionResult
from ai_project.vision.line_tracing import LineSegment


@dataclass
class DiagramGraph:
    graph: nx.Graph

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {"id": node, **data}
                for node, data in self.graph.nodes(data=True)
            ],
            "edges": [
                {"source": u, "target": v, **data}
                for u, v, data in self.graph.edges(data=True)
            ],
        }


class GraphBuilder:
    """Aggregate components and line segments into a topological graph."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        self.cfg = runtime_config

    def build(self, detections: DetectionResult, wires: List[LineSegment]) -> DiagramGraph:
        graph = nx.Graph()

        for idx, (box, label, score) in enumerate(
            zip(detections.boxes, detections.labels, detections.scores)
        ):
            graph.add_node(
                f"component_{idx}",
                label=label,
                score=score,
                bounding_box=box,
            )

        for idx, segment in enumerate(wires):
            graph.add_edge(
                f"wire_{idx}_start",
                f"wire_{idx}_end",
                start=segment.start,
                end=segment.end,
                confidence=segment.confidence,
            )

        return DiagramGraph(graph)
