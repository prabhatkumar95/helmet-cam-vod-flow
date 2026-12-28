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

## Current Status (2026-12-27)
- **Repository**: Consolidated into standalone `helmet-cam-vod-flow/` and synced with `origin/main`.
- **Task Reframing**: Shifted from circular static `YOLOv8n` presence classification to **multi-axis ego-compensated, class-agnostic dynamic hazard estimation for unstructured Indian mixed traffic** ([task_definition.md](task_definition.md)).
- **Leak-Free Data Splits**: Built deterministic **ride-date-grouped splits** (`data/create_grouped_splits.py`: `4,270` valid clips, `75` dates, `0` date overlap across train/val/test).
- **Flow Backend Benchmark**: On `40` hard Indian clips, **`RAFT-Small`** beats Farneback in both speed (`60.6` vs `23.7 FPS`, **`2.6×` faster**) and night accuracy (**`-39%` to `-40%` warp MAE**), while **`Sparse PyrLK`** matches ego-motion consensus at **`190.7 FPS` on CPU** ([flow_backend_comparison.md](experiments/flow_backend_comparison.md)).
- **70-Hour Disk-Free Mining**: Scanned `4,268 / 4,270` clips via `PyrLK` and refined the top `100` active on-road stress clips via GPU `RAFT-Small` in `35m 09s` with `0 GB` extra video cache ([full_corpus_mining.md](experiments/full_corpus_mining.md)).
- **Tests**: `26 / 26` unit tests passing (`python -m unittest discover -s tests`).

## Next Steps on Resume
1. ~~Render a fresh **`RAFT-Small` + `PyrLK` portfolio demo video** using the top mined on-road clips (fix header banner `fontScale` from `0.62` → `0.50`).~~ *(Done 2026-12-28: `54.4 FPS` combined, `30.0s` MP4.)*
2. ~~Switch `severe_shake_or_bump` detection in `src/features/ego_motion_comp.py` to **temporal jerk** (`|tilt_t - tilt_{t-1}|`) to separate real potholes from camera mount pitch.~~ *(Done 2026-12-28: bump flags dropped `51.6% → 8.2%`, `-84%` false alarms; `28/28` tests passing.)*
3. Curate a small **gold human-verified test slice** from the `20` held-out `test` candidates in `runs/full_mining/raft_refined_candidates.json` (zero date leakage) to calibrate hazard thresholds via PR/ROC curves.
4. ~~Build and evaluate the **5×2 sector-hazard baseline** + end-to-end latency report.~~ *(Done 2026-12-28: `70.2% → 6.0%` alert rate, `21.0 FPS` end-to-end; `32/32` tests passing — [sector_hazard_baseline.md](experiments/sector_hazard_baseline.md).)*
5. Optimize `ego_comp_and_sectors` (`23.6 ms`, 50% of runtime) by moving Sampson computation to GPU or reusing `PyrLK` `H/F` (projected `21 → ~38+ FPS`).

## Key Links
- [Task Definition](task_definition.md): Multi-axis helmet-cam + Indian mixed-traffic I/O spec.
- [Dataset Stratification & Grouped Splits](experiments/dataset_stratification.md): Nested splits and leak-free ride-date-grouped split details.
- [Optical Flow Baseline & Ablation Log](experiments/optical_flow_baselines.md): Stage-1 YOLOv8n smoke test and negative RGB+Flow ablation.
- [Ego-Motion Compensation Prototype](experiments/ego_motion_compensation.md): 8-DoF RANSAC homography & epipolar Sampson findings.
- [Flow Backend Comparison](experiments/flow_backend_comparison.md): Farneback vs. PyrLK vs. RAFT-Small/Large benchmark.
- [Full 70-Hour Corpus Mining Log](experiments/full_corpus_mining.md): Telemetry across `4,268` clips and `100` RAFT-refined candidates.
- [Base Configurations](../config/base/default.yaml): Default hyperparameters and paths.
- [Project Rules](../GEMINI.md): Core mandates for the workspace.
