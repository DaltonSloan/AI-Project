# System Architecture Overview

## Pipeline Stages

1. **Ingestion**
   - Accept raster images (`.png`, `.jpg`), PDFs (first convert to raster pages), or raw scans.
   - Normalize resolution, remove scan artifacts, and standardize contrast/brightness.
   - Persist inputs alongside metadata (`source`, `resolution`, `date_captured`) for provenance.

2. **Component Detection**
   - Train YOLOv8 / Detectron2 models to recognize electrical symbols (resistors, switches, breakers, transformers, etc.).
   - Post-process detections with non-max suppression tuned to diagram density.
   - Augment detections with class-specific cues (e.g., orientation for switches).

3. **Line Extraction**
   - Run edge detection + adaptive thresholding to isolate strokes.
   - Apply probabilistic Hough transform or morphological skeletonization to track wires.
   - Merge colinear segments, snap line endpoints to nearby component terminals, and remove noise.

4. **Graph Construction**
   - Represent each component as a node with terminal metadata.
   - Convert traced wires into edges, handling junctions/branches with heuristics or learned rules.
   - Validate the resulting graph (check for dangling nodes, overlapping edges, etc.).

5. **Export & Reporting**
   - Produce JSON/CSV exports that capture components, connections, and hierarchies.
   - Allow downstream adapters to map graphs into simulation tools or asset-management systems.

## Data Handling

- Store raw diagrams under `data/raw/` (keep large assets out of version control).
- Use `data/processed/` for pre-processed tensors or graph caches.
- Track experiments and models with a lightweight run registry (e.g., `Pytorch Lightning` logs, `MLflow`, or `Weights & Biases`) stored outside the repository or inside `logs/`.

## Module Responsibilities

- `ai_project.io`: Loading/saving assets, PDF conversion, metadata logging.
- `ai_project.vision`: Detection models, OCR, glyph identification, line tracing utilities.
- `ai_project.graph`: Graph assembly, validation, and export routines.
- `ai_project.pipelines`: High-level orchestration (CLI entry points, batch processing).
- `ai_project.utils`: Shared helpers (configuration, logging, geometry math).

## Stretch Goals

- Build an annotation tool or integrate with Label Studio for efficient dataset labeling.
- Add semi-supervised refinement for diagrams with sparse annotations.
- Develop a web UI to review exported graphs alongside original diagrams.
