"""Centralized configuration handling for the AI project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv


load_dotenv()  # Load environment variables once on import.


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_raw: Path
    data_processed: Path
    models: Path
    notebooks: Path


def resolve_project_paths(base_dir: Path | None = None) -> ProjectPaths:
    base = base_dir or Path(__file__).resolve().parents[2]
    return ProjectPaths(
        root=base,
        data_raw=base / "data" / "raw",
        data_processed=base / "data" / "processed",
        models=base / "models",
        notebooks=base / "notebooks",
    )


def load_runtime_config() -> Dict[str, Any]:
    paths = resolve_project_paths()
    return {
        "paths": paths,
        "default_model": "yolov8n.pt",
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "max_image_size": 2048,
        "canny_low_threshold": 40,
        "canny_high_threshold": 140,
        "hough_threshold": 70,
        "hough_min_line_length": 30,
        "hough_max_line_gap": 15,
        "merge_angle_tolerance": 6,
        "merge_distance_tolerance": 12,
        "curve_min_length": 25,
        "curve_max_length": 400,
        "curve_approx_epsilon": 3.5,
        "curve_min_segment_length": 8,
        "curve_confidence": 0.85,
        "curve_bus_snap_distance": 10,
        "symbol_min_area": 45,
        "symbol_min_length": 20,
        "text_lang": "eng",
        "text_min_confidence": 0.65,
        "text_padding": 4,
        "text_kernel_size": 3,
        "text_invert": True,
        "text_binarize": True,
        "text_psm": 6,
        "text_scales": [1.0, 1.5],
        "text_merge_iou": 0.3,
        "text_merge_distance": 12,
        "text_min_width": 10,
        "text_min_height": 8,
        "text_min_alnum_chars": 2,
        "text_token_allowlist": ["A", "B", "G", "M", "UPS", "kV"],
        "glyph_min_radius": 8,
        "glyph_max_radius": 40,
        "glyph_hough_param1": 120,
        "glyph_hough_param2": 20,
        "glyph_circle_dp": 1.2,
        "glyph_circle_min_dist": 20,
        "glyph_classification_psm": 10,
    }


__all__ = ["load_runtime_config", "resolve_project_paths", "ProjectPaths"]
