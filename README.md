# AI-Assisted Electrical Diagram Interpreter

This project aims to build an end-to-end system that can ingest electrical line diagrams, identify the components they contain, and export a structured representation of the circuitry. The tooling here is intended to give you a clean starting point for iterating on computer-vision models, line-tracing algorithms, and graph-based reasoning.

## Goals

- **Ingest** hand-drawn or printed electrical line diagrams from scans, images, or PDFs.
- **Detect and classify** electrical components such as resistors, switches, breakers, and transformers using modern object-detection models (YOLOv8, Detectron2, etc.).
- **Extract wiring topology** by tracing connecting lines, snapping endpoints, and resolving ambiguous overlaps.
- **Generate structured data** (JSON, CSV) that captures components, hierarchies, and connectivity for downstream analysis or simulation pipelines.

## Repository Layout

```
AI_Project/
├── data/               # Storage for raw and processed diagram datasets (gitignored)
├── docs/               # Project briefs, research notes, and design sketches
├── models/             # Exported trained weights (gitignored)
├── notebooks/          # Experiments and exploratory work
├── scripts/            # Utility scripts (training, evaluation, dataset prep)
├── src/ai_project/     # Library code for ingestion, vision, graph reasoning, and pipelines
└── tests/              # Pytest-based unit/integration tests
```

## Quickstart

1. **Create a virtual environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run starter checks**
   ```bash
   python -m pytest
   ```

## Key Dependencies

- `ultralytics` or `torchvision` for YOLO/Detectron backbones
- `opencv-python` for image pre-processing and line tracing
- `networkx` for graph construction and manipulation
- `shapely` for geometric reasoning when merging or splitting line segments
- `pydantic` for structured export schemas
- `pytesseract` (plus the system Tesseract OCR binary) for reading textual labels
- `opencv-python` heuristics + Tesseract for lightweight glyph detection

> Install-time GPU acceleration (CUDA/cuDNN) is optional but recommended for training and evaluation.

## Next Steps

- Collect a representative dataset of electrical diagrams and annotate component bounding boxes.
- Prototype a detection baseline using Ultralytics YOLOv8.
- Research robust line-following algorithms (probabilistic Hough transforms, Ramer–Douglas–Peucker simplification, etc.).
- Add OCR-assisted label extraction via `python scripts/visualize_text_recognition.py --image data/One-Line-Sample.png`.
- Combine wiring + OCR overlays with `python scripts/visualize_diagram_analysis.py --image data/One-Line-Sample.png`.
- Prototype glyph detection via `python scripts/visualize_glyphs.py --image data/One-Line-Sample.png`.
- Define JSON/CSV export schemas and graph validation rules.
- Add continuous integration for linting (`ruff`), formatting (`black`), and testing (`pytest`).

## Additional Resources

Store any design sketches, performance metrics, or meeting notes in `docs/`. Use the `notebooks/` folder for small-scale experiments and keep production-ready code under `src/ai_project/`.
