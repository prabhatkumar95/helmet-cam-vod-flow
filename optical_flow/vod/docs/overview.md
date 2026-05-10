# Project Overview: Vulnerable Object Detection (VOD)

## Goal
The primary objective of this project is to detect vulnerable objects (like pedestrians, cyclists, etc.) from helmet cam videos. We leverage a combination of vision models (YOLO) and motion analysis (Optical Flow) to identify and track objects of interest in dynamic environments.

## Architecture
The project is structured to separate data processing from model experimentation:
- **Data Analysis**: Scripts in the root `data/` directory handle large-scale video processing and statistics extraction.
- **Core Codebase**: The `optical_flow/vod/src/` directory contains modular components for:
  - `features/`: Optical flow calculation and feature engineering.
  - `models/`: Architectural definitions.
  - `training/`: Specialized training loops.
  - `visualization/`: Tools for overlaying results on video.

## Current Status
- Initial dataset scanning scripts are implemented in `data/analyze_videos.py`.
- Modular structure for the core codebase is established in `optical_flow/vod/src/`.
- Hierarchical documentation and improved folder structure have been initialized.

## Key Links
- [Dataset Stratification Log](experiments/dataset_stratification.md): Details on how the 100-video representative subset was created.
- [Experiment Logs](experiments/): (Folder containing Level 2 summaries)
- [Base Configurations](../config/base/): Default hyperparameters and paths.
- [Project Rules](../../GEMINI.md): Core mandates for the workspace.
