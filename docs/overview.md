# Project Overview: Vulnerable Object Detection (VOD)

## Goal
The primary objective of this project is to detect vulnerable objects (like pedestrians, cyclists, etc.) from helmet cam videos. We leverage a combination of vision models (YOLO) and motion analysis (Optical Flow) to identify and track objects of interest in dynamic environments.

## Architecture
The project is structured in a flat, self-contained repository (`helmet-cam-vod-flow/`):
- **Data Analysis**: Scripts in `data/` handle large-scale video processing, stats extraction, and dataset splitting.
- **Core Codebase**: `src/` contains modular components for:
  - `data_utils/`: Cached PyTorch datasets.
  - `features/`: Optical flow caching and pseudo-labeling.
  - `models/`: Architectural definitions.
  - `training/`: YAML-driven training loops.
  - `evaluation/`: Metrics and condition-breakdown evaluation.
  - `visualization/`: Tools for overlaying results on video.

## Current Status
- Subset `100` extracted (99 valid videos, 86,525 frame/flow pairs) and pseudo-labeled with `YOLOv8n`.
- Baseline training/evaluation pipeline complete; controlled RGB+Flow vs RGB-only ablation logged.
- Repository consolidated into `helmet-cam-vod-flow/` and synced with GitHub.

## Key Links
- [Dataset Stratification Log](experiments/dataset_stratification.md): Details on how the stratified nested subsets were created.
- [Optical Flow Baseline & Ablation Log](experiments/optical_flow_baselines.md): Smoke test and controlled ablation results.
- [Base Configurations](../config/base/default.yaml): Default hyperparameters and paths.
- [Project Rules](../GEMINI.md): Core mandates for the workspace.
