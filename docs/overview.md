# Project Overview: Ego-Compensated VOD for Indian Mixed Traffic

## Goal
Estimate **dynamic hazard for vulnerable road users** (pedestrians, cyclists, two-wheelers, animals, handcarts) from a single multi-axis helmet camera under real Indian mixed-traffic conditions — where camera shake, head turns, and bumps dominate naive motion signals. The system fuses **ego-motion compensation**, **Indian-road object detection/tracking**, and an **approximate 360° Rider Surround HUD** with directional warnings.

## Architecture
The project is a flat, self-contained repository (`helmet-cam-vod-flow/`):
- **Data Analysis**: Scripts in `data/` handle large-scale video processing, stats extraction, and leak-free ride-date-grouped splits.
- **Core Codebase**: `src/` contains modular components for:
  - `data_utils/`: Cached PyTorch datasets.
  - `features/`: Ego-motion compensation (PyrLK homography + temporal jerk), fused `YOLO11x + YOLOWorld-X → ByteTrack` with rider+bike merging, traffic dynamics (rolling ego state, `TrackBuffer` trails, EMA focus), monocular depth, and 360° surround memory + warnings.
  - `models/`: Architectural definitions.
  - `training/`: YAML-driven training loops (knowledge distillation).
  - `evaluation/`: Direction/focus metrics and condition-breakdown evaluation.
  - `visualization/`: Dark-mode BEV / Rider Surround HUD renderers and demo pipelines.

## Current Status (2026-12-28)
- **Repository**: Consolidated into standalone `helmet-cam-vod-flow/` and synced with `origin/main`.
- **Task Reframing**: Shifted from circular static `YOLOv8n` presence classification to **multi-axis ego-compensated, class-agnostic dynamic hazard estimation for unstructured Indian mixed traffic** ([task_definition.md](task_definition.md)).
- **Leak-Free Data Splits**: Built deterministic **ride-date-grouped splits** (`data/create_grouped_splits.py`: `4,270` valid clips, `75` dates, `0` date overlap across train/val/test).
- **Flow Backend Benchmark**: On `40` hard Indian clips, **`RAFT-Small`** beats Farneback in both speed (`60.6` vs `23.7 FPS`, **`2.6×` faster**) and night accuracy (**`-39%` to `-40%` warp MAE**), while **`Sparse PyrLK`** matches ego-motion consensus at **`190.7 FPS` on CPU** ([flow_backend_comparison.md](experiments/flow_backend_comparison.md)).
- **70-Hour Disk-Free Mining**: Scanned `4,268 / 4,270` clips via `PyrLK` and refined the top `100` active on-road stress clips via GPU `RAFT-Small` in `35m 09s` with `0 GB` extra video cache ([full_corpus_mining.md](experiments/full_corpus_mining.md)).
- **5×2 Sector Baseline & SOTA Silver Labels**: Alert rate cut **`70.2% → 6.0%`** (`21.0 FPS` E2E, [sector_hazard_baseline.md](experiments/sector_hazard_baseline.md)); fused `yolo11x + yoloworld_x` (`4,476` boxes, `165` `auto_rickshaw`, **`128` COCO overrides**, [sota_preannotation.md](experiments/sota_preannotation.md)); confirmed static-box occupancy ≠ dynamic hazard (`AUC=0.470`).
- **Rider-Attention CVAT & Road-Reference Pilots**: Completed blind (`n=5`) + `GazeAhead` assisted (`n=5`) CVAT reviews, rendered temporal heatmap overlays, and tested a pavement-seam road-forward cue (`+0.97 pp` corridor mass, `16.1 px` median peak shift — [rider_attention_cvat.md](experiments/rider_attention_cvat.md)).
- **Long-Term Traffic-Dynamics Prototype**: Added rolling `PyrLK` ego state, fused `YOLO11x + yolov8x-worldv2 → ByteTrack` (`329` `auto_rickshaw` obs, `−12.2%` ID fragmentation), **ego-compensated `TrackBuffer` trails** (false `crossing_in` **`−37.4%` to `−74.3%`**, false `parallel` **`−46.3%` to `−60.2%`**), and EMA focus-direction heatmap (`adj_CC`: `0.8523 → 0.9703`, CoM jitter: `30.57 → 12.17 px` / `−60.2%`; [traffic_dynamics_prototype.md](experiments/traffic_dynamics_prototype.md)).
- **Focus-Direction Fusion Ablation (Locked Baseline)**: Tested `Center` vs `GazeAhead` vs `GazeAhead + ego-compensated fused tracks` vs `+ gated RAFT-Small` across `270` val + `540` held-out `test` frames ([focus_direction_fusion_ablation.md](experiments/focus_direction_fusion_ablation.md)). Locked **`gazeahead_traj`** (`adj_CC=0.9941`, jitter `8.52 px`); dropped gated `RAFT-Small` from the default path (`92.8%` identical top bin, visually indistinguishable, `+13.6%` jitter).
- **Real-Time Latency Profile**: Found `traj_heatmap_640x360` (`8.99 ms`) was the single slowest stage; `160×90` upsampled heatmap cuts it **`14.7×` (`0.61 ms`)** → teacher `53.9 FPS` (`world` stride-3) and lightweight `yolov8n` **`88.9 FPS`** ([realtime_latency_profile.md](experiments/realtime_latency_profile.md)).
- **Rider Surround BEV HUD + Rider Merging**: Built dual-mode dark-mode BEV (`Fast Flat-Ground` vs `Depth Anything V2 Small`) with **processing-level rider/pillion merging** (`--merge-riders`: duplicate `person` tracks **`2,782 → 371` / `−86.7%`**, wall time **`51.7s → 45.6s`**, `665` `auto_rickshaw` obs; [tesla_bev_surround_hud.md](experiments/tesla_bev_surround_hud.md)).
- **360° Memory, Rider Focus Bubble & 3-Tier Warnings**: Added `SurroundMemory360`, `filter_rider_focus()` (`≤ 15 m`, top-6 live + top-5 ghosts → **`−55.6%` to `−77.8%` clutter**), and `WarningEngine` (`4 × 15 s` / `900` frames: Tier-0 `47.7%`, Tier-1 `48.6%`, **Tier-2 `3.8%`**; [surround_360_warnings.md](experiments/surround_360_warnings.md)).
- **Tests**: `178 / 178` unit tests passing (`python -m unittest discover -s tests`).

## Next Steps on Resume
1. ~~Render a fresh **`RAFT-Small` + `PyrLK` portfolio demo video** using the top mined on-road clips (fix header banner `fontScale` from `0.62` → `0.50`).~~ *(Done 2026-12-28: `54.4 FPS` combined, `30.0s` MP4.)*
2. ~~Switch `severe_shake_or_bump` detection in `src/features/ego_motion_comp.py` to **temporal jerk** (`|tilt_t - tilt_{t-1}|`) to separate real potholes from camera mount pitch.~~ *(Done 2026-12-28: bump flags dropped `51.6% → 8.2%`, `-84%` false alarms; `28/28` tests passing.)*
3. Fill in `verified_hazard_sectors` in `runs/gold_preannotations/verify_sheet.csv` (20 held-out `test` clips, zero date leakage) and/or expand temporal attention span reviews in CVAT to calibrate thresholds on true dynamic-hazard / attention labels.
4. ~~Build and evaluate the **5×2 sector-hazard baseline** + end-to-end latency report.~~ *(Done 2026-12-28: `70.2% → 6.0%` alert rate, `21.0 FPS` end-to-end; `32/32` tests passing — [sector_hazard_baseline.md](experiments/sector_hazard_baseline.md).)*
5. Optimize `ego_comp_and_sectors` (`23.6 ms`, 50% of runtime) by moving Sampson computation to GPU or reusing `PyrLK` `H/F` (projected `21 → ~38+ FPS`).
6. Record a short parked calibration clip (facing a distant eye-height landmark) if reusing the helmet mount for future calibrated attention overlays.

## Key Links
- [Task Definition](task_definition.md): Multi-axis helmet-cam + Indian mixed-traffic I/O spec.
- [Dataset Stratification & Grouped Splits](experiments/dataset_stratification.md): Nested splits and leak-free ride-date-grouped split details.
- [Optical Flow Baseline & Ablation Log](experiments/optical_flow_baselines.md): Stage-1 YOLOv8n smoke test and negative RGB+Flow ablation.
- [Ego-Motion Compensation Prototype](experiments/ego_motion_compensation.md): 8-DoF RANSAC homography & epipolar Sampson findings.
- [Flow Backend Comparison](experiments/flow_backend_comparison.md): Farneback vs. PyrLK vs. RAFT-Small/Large benchmark.
- [Full 70-Hour Corpus Mining Log](experiments/full_corpus_mining.md): Telemetry across `4,268` clips and `100` RAFT-refined candidates.
- [Sector-Hazard Baseline & Latency](experiments/sector_hazard_baseline.md): Alert-rate suppression and E2E latency on held-out test clips.
- [SOTA Pre-Annotation & Fusion](experiments/sota_preannotation.md): `yolo11x` + `yolov8x-worldv2` comparison, silver fusion, and static-box ROC sweep.
- [Rider-Attention CVAT & Road Reference](experiments/rider_attention_cvat.md): Blind/assisted CVAT pilots, `GazeAhead` temporal overlays, and pavement-seam cue comparison.
- [Long-Term Traffic-Dynamics Prototype](experiments/traffic_dynamics_prototype.md): Rolling ego state, `YOLO11x + ByteTrack` trails, EMA stability lift, and qualitative audit findings.
- [Focus-Direction Fusion Ablation](experiments/focus_direction_fusion_ablation.md): 4-way val pilot + 6-clip held-out `test` blind check locking `gazeahead_traj` baseline.
- [Real-Time Latency Profile](experiments/realtime_latency_profile.md): Per-stage RTX 3090 timings (`31.2 → 53.9 → 88.9 FPS` modes).
- [Rider Surround BEV HUD](experiments/tesla_bev_surround_hud.md): Dual-mode dark-mode BEV (`Flat-Ground` vs `Depth Anything V2 Small`) + `3.45 MB` portfolio GIF.
- [360° Memory & 3-Tier Warnings](experiments/surround_360_warnings.md): Decaying ghost memory ring + calm 3-tier directional warning engine.
- [Base Configurations](../config/base/default.yaml): Default hyperparameters and paths.
- [Documentation Index](README.md): Full documentation hub (architecture, experiments, demos, setup).
