"""Line tracing utilities to recover wiring from diagrams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
import math

import cv2
import numpy as np

from ai_project.vision.detector import DetectionResult


@dataclass
class LineSegment:
    start: Tuple[int, int]
    end: Tuple[int, int]
    confidence: float


class LineTracer:
    """Extract line segments from a diagram image."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        self.cfg = runtime_config
        self.max_image_size = runtime_config.get("max_image_size", 2048)
        self.canny_low = runtime_config.get("canny_low_threshold", 50)
        self.canny_high = runtime_config.get("canny_high_threshold", 150)
        self.hough_threshold = runtime_config.get("hough_threshold", 80)
        self.hough_min_line_length = runtime_config.get("hough_min_line_length", 40)
        self.hough_max_line_gap = runtime_config.get("hough_max_line_gap", 10)
        self.merge_angle_tolerance = runtime_config.get("merge_angle_tolerance", 5)
        self.merge_distance_tolerance = runtime_config.get("merge_distance_tolerance", 10)
        self.curve_min_length = runtime_config.get("curve_min_length", 20)
        self.curve_max_length = runtime_config.get("curve_max_length", 300)
        self.curve_approx_epsilon = runtime_config.get("curve_approx_epsilon", 3.0)
        self.curve_min_segment_length = runtime_config.get("curve_min_segment_length", 6)
        self.curve_confidence = runtime_config.get("curve_confidence", 0.8)
        self.curve_bus_snap_distance = runtime_config.get("curve_bus_snap_distance", 8)
        self.symbol_min_area = runtime_config.get("symbol_min_area", 30)
        self.symbol_min_length = runtime_config.get("symbol_min_length", 15)

    def trace(self, image_path: Path, detections: DetectionResult) -> List[LineSegment]:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Unable to read diagram image: {image_path}")

        image = self._resize_if_needed(image)
        preprocessed = self._preprocess_image(image)
        edges = cv2.Canny(preprocessed, self.canny_low, self.canny_high, apertureSize=3)

        straight_segments = self._detect_straight_segments(edges)
        curved_segments = self._filter_curved_segments(
            self._extract_curve_segments(preprocessed),
            straight_segments,
        )
        all_segments = straight_segments + curved_segments

        return self._merge_colinear_segments(all_segments)

    def _resize_if_needed(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        if max(height, width) <= self.max_image_size:
            return image

        scale = self.max_image_size / float(max(height, width))
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (5, 5), 0)
        adaptive = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            3,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(adaptive, cv2.MORPH_CLOSE, kernel, iterations=1)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = self._remove_small_components(opened)
        return cleaned

    def _remove_small_components(self, binary_image: np.ndarray) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
        mask = np.zeros_like(binary_image)
        for label in range(1, num_labels):
            _, _, width, height, area = stats[label]
            if area < self.symbol_min_area and max(width, height) < self.symbol_min_length:
                continue
            mask[labels == label] = 255
        return mask

    def _detect_straight_segments(self, edges: np.ndarray) -> List[LineSegment]:
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.hough_min_line_length,
            maxLineGap=self.hough_max_line_gap,
        )

        segments: List[LineSegment] = []
        if lines is None:
            return segments

        for x1, y1, x2, y2 in lines[:, 0]:
            segments.append(LineSegment((int(x1), int(y1)), (int(x2), int(y2)), confidence=1.0))

        return segments

    def _extract_curve_segments(self, binary_image: np.ndarray) -> List[LineSegment]:
        contours, _ = cv2.findContours(binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        segments: List[LineSegment] = []

        for contour in contours:
            if len(contour) < 2:
                continue

            arc_length = cv2.arcLength(contour, False)
            if arc_length < self.curve_min_length or arc_length > self.curve_max_length:
                continue

            epsilon = self.curve_approx_epsilon
            approx = cv2.approxPolyDP(contour, epsilon, False)
            points = [tuple(point[0]) for point in approx] # pyright: ignore[reportIndexIssue]
            if len(points) < 2:
                continue

            for p1, p2 in zip(points, points[1:]):
                if np.linalg.norm(np.array(p1) - np.array(p2)) < self.curve_min_segment_length:
                    continue
                segments.append(LineSegment(tuple(map(int, p1)), tuple(map(int, p2)), self.curve_confidence)) # pyright: ignore[reportArgumentType]

        return segments

    def _filter_curved_segments(
        self,
        curves: List[LineSegment],
        straight_segments: List[LineSegment],
    ) -> List[LineSegment]:
        if not curves:
            return []
        if not straight_segments:
            return curves

        filtered: List[LineSegment] = []
        for curve in curves:
            if self._curve_near_straight_segments(curve, straight_segments):
                filtered.append(curve)
        return filtered

    def _curve_near_straight_segments(self, curve: LineSegment, straight_segments: List[LineSegment]) -> bool:
        for straight in straight_segments:
            dist_start = self._point_segment_distance(np.array(curve.start, dtype=float), straight)
            dist_end = self._point_segment_distance(np.array(curve.end, dtype=float), straight)
            if min(dist_start, dist_end) <= self.curve_bus_snap_distance:
                return True
        return False

    def _merge_colinear_segments(self, segments: List[LineSegment]) -> List[LineSegment]:
        if not segments:
            return segments

        changed = True
        working = segments
        while changed:
            changed = False
            result: List[LineSegment] = []
            for seg in working:
                merged = False
                for idx, existing in enumerate(result):
                    combined = self._try_merge_segments(existing, seg)
                    if combined is not None:
                        result[idx] = combined
                        merged = True
                        changed = True
                        break
                if not merged:
                    result.append(seg)
            working = result
        return working

    def _try_merge_segments(self, seg_a: LineSegment, seg_b: LineSegment) -> LineSegment | None:
        if not self._segments_can_merge(seg_a, seg_b):
            return None
        return self._merge_segments(seg_a, seg_b)

    def _segments_can_merge(self, seg_a: LineSegment, seg_b: LineSegment) -> bool:
        angle_a = self._segment_angle(seg_a)
        angle_b = self._segment_angle(seg_b)
        angle_diff = min(abs(angle_a - angle_b), 180 - abs(angle_a - angle_b))
        if angle_diff > self.merge_angle_tolerance:
            return False

        p1_a, _, unit, length_a = self._segment_vectors(seg_a)
        if length_a == 0:
            return False

        start_b = np.array(seg_b.start, dtype=float)
        end_b = np.array(seg_b.end, dtype=float)

        distances = [
            self._point_line_distance(start_b, p1_a, unit),
            self._point_line_distance(end_b, p1_a, unit),
        ]
        if max(distances) > self.merge_distance_tolerance:
            return False

        t_start = np.dot(start_b - p1_a, unit)
        t_end = np.dot(end_b - p1_a, unit)
        min_b, max_b = sorted((t_start, t_end))
        min_a, max_a = 0.0, length_a
        gap = self.merge_distance_tolerance
        if max_b < min_a - gap or min_b > max_a + gap:
            return False

        return True

    def _merge_segments(self, seg_a: LineSegment, seg_b: LineSegment) -> LineSegment:
        p1_a, _, unit, length_a = self._segment_vectors(seg_a)
        t_values = [0.0, length_a]
        for point in (seg_b.start, seg_b.end):
            t_values.append(np.dot(np.array(point, dtype=float) - p1_a, unit))

        min_t = min(t_values)
        max_t = max(t_values)
        start_point = p1_a + min_t * unit
        end_point = p1_a + max_t * unit

        return LineSegment(
            start=tuple(int(round(coord)) for coord in start_point), # pyright: ignore[reportArgumentType]
            end=tuple(int(round(coord)) for coord in end_point), # pyright: ignore[reportArgumentType]
            confidence=max(seg_a.confidence, seg_b.confidence),
        )

    def _segment_angle(self, segment: LineSegment) -> float:
        dx = segment.end[0] - segment.start[0]
        dy = segment.end[1] - segment.start[1]
        return math.degrees(math.atan2(dy, dx)) % 180

    def _segment_vectors(self, segment: LineSegment) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        start = np.array(segment.start, dtype=float)
        end = np.array(segment.end, dtype=float)
        direction = end - start
        length = np.linalg.norm(direction)
        if length == 0:
            unit = np.array([1.0, 0.0])
        else:
            unit = direction / length
        return start, end, unit, length # pyright: ignore[reportReturnType]

    def _point_line_distance(self, point: np.ndarray, line_point: np.ndarray, direction_unit: np.ndarray) -> float:
        vec = point - line_point
        return abs(direction_unit[0] * vec[1] - direction_unit[1] * vec[0])

    def _point_segment_distance(self, point: np.ndarray, segment: LineSegment) -> float:
        start = np.array(segment.start, dtype=float)
        end = np.array(segment.end, dtype=float)
        seg_vec = end - start
        seg_len_sq = float(np.dot(seg_vec, seg_vec))
        if seg_len_sq == 0:
            return float(np.linalg.norm(point - start))
        t = float(np.clip(np.dot(point - start, seg_vec) / seg_len_sq, 0.0, 1.0))
        projection = start + t * seg_vec
        return float(np.linalg.norm(point - projection))
