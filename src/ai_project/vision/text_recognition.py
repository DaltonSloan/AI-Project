"""OCR utilities for diagram text extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import cv2
import numpy as np

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
    from pytesseract import TesseractNotFoundError
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    pytesseract = None  # type: ignore
    TesseractOutput = None  # type: ignore
    TesseractNotFoundError = RuntimeError  # type: ignore


@dataclass
class TextAnnotation:
    text: str
    bounding_box: Tuple[int, int, int, int]
    confidence: float


class DiagramTextRecognizer:
    """Run OCR over diagram labels using Tesseract."""

    def __init__(self, runtime_config: Dict[str, Any]) -> None:
        if pytesseract is None:
            raise ImportError(
                "pytesseract is required for TextRecognizer. Install it via `pip install pytesseract` "
                "and ensure the Tesseract binary is available in your PATH."
            )

        self.cfg = runtime_config
        try:
            pytesseract.get_tesseract_version()
        except TesseractNotFoundError as exc:  # pragma: no cover - runtime check
            raise RuntimeError(
                "Tesseract OCR binary is not available. Install it (e.g., `brew install tesseract`) "
                "and ensure it is on your PATH."
            ) from exc
        self.language = runtime_config.get("text_lang", "eng")
        self.min_confidence = runtime_config.get("text_min_confidence", 0.65)
        self.padding = runtime_config.get("text_padding", 4)
        self.kernel_size = runtime_config.get("text_kernel_size", 3)
        self.invert = runtime_config.get("text_invert", True)
        self.binarize = runtime_config.get("text_binarize", True)
        self.psm = runtime_config.get("text_psm", 6)
        scales = runtime_config.get("text_scales", [1.0])
        if isinstance(scales, (int, float)):
            scales = [float(scales)]
        self.scales = [float(scale) for scale in scales if isinstance(scale, (int, float)) and scale > 0]
        if not self.scales:
            self.scales = [1.0]
        self.merge_iou = runtime_config.get("text_merge_iou", 0.3)
        self.merge_distance = runtime_config.get("text_merge_distance", 12)
        self.min_width = runtime_config.get("text_min_width", 8)
        self.min_height = runtime_config.get("text_min_height", 6)
        self.min_alnum_chars = runtime_config.get("text_min_alnum_chars", 2)
        allowlist = runtime_config.get("text_token_allowlist", [])
        self.token_allowlist = {token.lower() for token in allowlist}

    def extract(self, image_path: Path) -> List[TextAnnotation]:
        image_path = Path(image_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Unable to read diagram image: {image_path}")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]

        annotations: List[TextAnnotation] = []
        for scale in self.scales:
            scaled = self._resize_image(gray, scale)
            processed = self._preprocess(scaled)
            data = self._run_tesseract(processed)
            annotations.extend(self._data_to_annotations(data, 1.0 / scale, width, height))

        return self._deduplicate_annotations(annotations)

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        image = gray
        image = cv2.GaussianBlur(image, (3, 3), 0)
        if self.binarize:
            _, image = cv2.threshold(
                image,
                0,
                255,
                cv2.THRESH_BINARY + cv2.THRESH_OTSU,
            )

        if self.invert:
            image = cv2.bitwise_not(image)

        if self.kernel_size > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (self.kernel_size, self.kernel_size),
            )
            image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=1)
        return image

    def _resize_image(self, image: np.ndarray, scale: float) -> np.ndarray:
        if scale == 1.0:
            return image
        height, width = image.shape[:2]
        new_size = (int(width * scale), int(height * scale))
        return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)

    def _run_tesseract(self, image: np.ndarray) -> Dict[str, List[str]]:
        return pytesseract.image_to_data(
            image,
            lang=self.language,
            config=f"--psm {self.psm}",
            output_type=TesseractOutput.DICT,
        )

    def _data_to_annotations(
        self,
        data: Dict[str, List[str]],
        inverse_scale: float,
        width: int,
        height: int,
    ) -> List[TextAnnotation]:
        annotations: List[TextAnnotation] = []
        n_items = len(data["text"])
        for idx in range(n_items):
            text = data["text"][idx].strip()
            if not text:
                continue

            try:
                conf_raw = float(data["conf"][idx])
            except ValueError:
                continue

            if conf_raw < 0:
                continue

            confidence = conf_raw / 100.0
            if confidence < self.min_confidence:
                continue

            x, y, w, h = (
                int(data["left"][idx]),
                int(data["top"][idx]),
                int(data["width"][idx]),
                int(data["height"][idx]),
            )

            if w < self.min_width or h < self.min_height:
                continue

            alnum_count = sum(char.isalnum() for char in text)
            if alnum_count < self.min_alnum_chars and text.lower() not in self.token_allowlist:
                continue

            pad = self.padding
            x1 = max(0, int(round((x - pad) * inverse_scale)))
            y1 = max(0, int(round((y - pad) * inverse_scale)))
            x2 = min(width, int(round((x + w + pad) * inverse_scale)))
            y2 = min(height, int(round((y + h + pad) * inverse_scale)))

            annotations.append(
                TextAnnotation(
                    text=text,
                    bounding_box=(x1, y1, x2, y2),
                    confidence=confidence,
                )
            )
        return annotations

    def _deduplicate_annotations(self, annotations: Iterable[TextAnnotation]) -> List[TextAnnotation]:
        unique: List[TextAnnotation] = []
        for annotation in annotations:
            merged = False
            for idx, existing in enumerate(unique):
                if (
                    existing.text.lower() == annotation.text.lower()
                    and (
                        self._iou(existing.bounding_box, annotation.bounding_box) >= self.merge_iou
                        or self._center_distance(existing.bounding_box, annotation.bounding_box)
                        <= self.merge_distance
                    )
                ):
                    if annotation.confidence > existing.confidence:
                        unique[idx] = annotation
                    merged = True
                    break
            if not merged:
                unique.append(annotation)
        return unique

    def _iou(self, box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = area_a + area_b - inter_area
        return inter_area / denom if denom > 0 else 0.0

    def _center_distance(
        self,
        box_a: Tuple[int, int, int, int],
        box_b: Tuple[int, int, int, int],
    ) -> float:
        ax = (box_a[0] + box_a[2]) / 2
        ay = (box_a[1] + box_a[3]) / 2
        bx = (box_b[0] + box_b[2]) / 2
        by = (box_b[1] + box_b[3]) / 2
        return float(np.hypot(ax - bx, ay - by))


__all__ = ["DiagramTextRecognizer", "TextAnnotation"]
