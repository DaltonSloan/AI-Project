"""Detect simple electrical glyphs (circles with labels) in diagrams."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

try:
    import pytesseract
except ModuleNotFoundError:  # pragma: no cover
    pytesseract = None  # type: ignore


@dataclass
class GlyphDetection:
    label: str
    bounding_box: Tuple[int, int, int, int]
    confidence: float
    metadata: Dict[str, Any]


class GlyphDetector:
    """Use classical CV + OCR to identify circular glyphs like motors and generators."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        self.cfg = runtime_config
        self.min_radius = runtime_config.get("glyph_min_radius", 8)
        self.max_radius = runtime_config.get("glyph_max_radius", 40)
        self.param1 = runtime_config.get("glyph_hough_param1", 120)
        self.param2 = runtime_config.get("glyph_hough_param2", 20)
        self.dp = runtime_config.get("glyph_circle_dp", 1.2)
        self.min_dist = runtime_config.get("glyph_circle_min_dist", 20)
        self.classification_psm = runtime_config.get("glyph_classification_psm", 10)
        self.edge_low = runtime_config.get("glyph_edge_low_threshold", 80)
        self.edge_high = runtime_config.get("glyph_edge_high_threshold", 200)
        self.min_edge_ratio = runtime_config.get("glyph_min_edge_ratio", 0.35)
        self.min_ring_contrast = runtime_config.get("glyph_min_ring_contrast", 18.0)
        self.ring_contrast_reference = runtime_config.get("glyph_ring_contrast_reference", 55.0)
        self.suppression_distance = runtime_config.get("glyph_suppression_distance", 18)

    def detect(self, image: Path | np.ndarray) -> List[GlyphDetection]:
        gray: np.ndarray
        if isinstance(image, np.ndarray):
            gray = image
            if gray.ndim == 3:
                gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        else:
            image_path = Path(image)
            gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(f"Unable to read diagram image: {image_path}")

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.edge_low, self.edge_high)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=self.dp,
            minDist=self.min_dist,
            param1=self.param1,
            param2=self.param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius,
        )

        detections: List[GlyphDetection] = []
        if circles is None:
            return detections

        ring_mask = np.zeros_like(edges, dtype=np.uint8)
        interior_mask = np.zeros_like(gray, dtype=np.uint8)

        for x_float, y_float, r_float in circles[0]:
            x, y, r = int(x_float), int(y_float), int(r_float)
            if not self._circle_within_bounds(gray, x, y, r):
                continue
            shape_score = self._circle_shape_score(gray, edges, x, y, r, ring_mask, interior_mask)
            if shape_score is None:
                continue
            bbox = (x - r, y - r, x + r, y + r)
            label, confidence = self._classify_circle(gray, x, y, r)
            combined_conf = max(confidence, shape_score)
            detections.append(
                GlyphDetection(
                    label=label,
                    bounding_box=bbox,
                    confidence=combined_conf,
                    metadata={"radius": r, "shape_score": shape_score},
                )
            )

        return self._suppress_overlaps(detections)

    def _classify_circle(self, gray_image: np.ndarray, x: int, y: int, r: int) -> Tuple[str, float]:
        if pytesseract is None:
            return "circle", 0.5

        pad = int(r * 0.6)
        x1 = max(0, x - r - pad)
        y1 = max(0, y - r - pad)
        x2 = min(gray_image.shape[1], x + r + pad)
        y2 = min(gray_image.shape[0], y + r + pad)
        crop = gray_image[y1:y2, x1:x2]
        if crop.size == 0:
            return "circle", 0.4

        crop_resized = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        _, binary = cv2.threshold(crop_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inverted = cv2.bitwise_not(binary)
        text = pytesseract.image_to_string(
            inverted,
            config=f"--psm {self.classification_psm}",
        ).strip().upper()

        if "G" in text:
            return "generator", 0.95
        if "M" in text:
            return "motor", 0.9
        if "UPS" in text:
            return "ups", 0.85

        return "circle", 0.5

    def _circle_within_bounds(self, image: np.ndarray, x: int, y: int, r: int) -> bool:
        height, width = image.shape[:2]
        return (
            r >= self.min_radius
            and r <= self.max_radius
            and x - r >= 0
            and y - r >= 0
            and x + r < width
            and y + r < height
        )

    def _circle_shape_score(
        self,
        gray_image: np.ndarray,
        edges: np.ndarray,
        x: int,
        y: int,
        r: int,
        ring_mask: np.ndarray,
        interior_mask: np.ndarray,
    ) -> float | None:
        ring_thickness = max(2, int(r * 0.15))
        pad = max(ring_thickness + 2, int(r * 0.25))
        height, width = gray_image.shape[:2]
        x1 = max(0, x - r - pad)
        y1 = max(0, y - r - pad)
        x2 = min(width, x + r + pad)
        y2 = min(height, y + r + pad)
        if x2 <= x1 or y2 <= y1:
            return None

        roi = np.s_[y1:y2, x1:x2]
        ring_roi = ring_mask[roi]
        ring_roi.fill(0)

        cv2.circle(ring_mask, (x, y), r, 255, thickness=ring_thickness)
        ring_pixels = cv2.countNonZero(ring_roi)
        if ring_pixels == 0:
            ring_roi.fill(0)
            return None

        edge_roi = edges[roi]
        edge_on_ring = cv2.bitwise_and(edge_roi, edge_roi, mask=ring_roi)
        edge_count = cv2.countNonZero(edge_on_ring)
        edge_ratio = edge_count / float(ring_pixels)
        if edge_ratio < self.min_edge_ratio:
            ring_roi.fill(0)
            return None

        interior_radius = max(1, r - ring_thickness - 1)
        if interior_radius <= 1:
            ring_roi.fill(0)
            return None

        gray_roi = gray_image[roi]
        interior_roi = interior_mask[roi]
        interior_roi.fill(0)
        cv2.circle(interior_mask, (x, y), interior_radius, 255, thickness=-1)
        inner_mean = cv2.mean(gray_roi, mask=interior_roi)[0]
        ring_mean = cv2.mean(gray_roi, mask=ring_roi)[0]
        contrast = inner_mean - ring_mean
        if contrast < self.min_ring_contrast:
            ring_roi.fill(0)
            interior_roi.fill(0)
            return None

        norm_contrast = max(0.0, min(contrast / self.ring_contrast_reference, 1.0))
        shape_score = float(0.6 * edge_ratio + 0.4 * norm_contrast)
        ring_roi.fill(0)
        interior_roi.fill(0)
        return min(shape_score, 1.0)

    def _suppress_overlaps(self, detections: List[GlyphDetection]) -> List[GlyphDetection]:
        if len(detections) <= 1 or self.suppression_distance <= 0:
            return detections

        suppressed: List[GlyphDetection] = []
        ordered = sorted(detections, key=lambda det: det.confidence, reverse=True)
        for det in ordered:
            bbox = det.bounding_box
            center_x = (bbox[0] + bbox[2]) * 0.5
            center_y = (bbox[1] + bbox[3]) * 0.5
            radius = float(det.metadata.get("radius", 0))
            keep = True
            for kept in suppressed:
                kbbox = kept.bounding_box
                kc_x = (kbbox[0] + kbbox[2]) * 0.5
                kc_y = (kbbox[1] + kbbox[3]) * 0.5
                kr = float(kept.metadata.get("radius", 0))
                distance = math.hypot(center_x - kc_x, center_y - kc_y)
                min_gap = max(self.suppression_distance, 0.5 * (radius + kr))
                if distance < min_gap:
                    keep = False
                    break
            if keep:
                suppressed.append(det)
        return suppressed


__all__ = ["GlyphDetector", "GlyphDetection"]
