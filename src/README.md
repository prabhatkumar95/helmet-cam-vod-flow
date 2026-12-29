# Source Package Map (`src/`)

Modular Python package powering ego-motion compensation, Indian-road detection/tracking, focus-direction fusion, approximate 360° surround memory, and dark-mode visualization.

| Subpackage | Key Modules | Purpose |
|---|---|---|
| **`features/`** | `ego_motion_comp.py` | 8-DoF RANSAC homography, Fundamental-matrix Sampson residual, ego-bike mask, temporal-jerk bump detection |
| | `mine_full_corpus.py` | Disk-free 2-stage `PyrLK` + `RAFT-Small` miner over `4,270` clips (`return_H=True` support) |
| | `fuse_silver_labels.py` | `yolo11x` + `yolov8x-worldv2` Indian-class synonym normalization & COCO override fusion |
| | `fused_tracker.py` | `TrackerBoxesAdapter`, `make_bytetracker`, and processing-level **`merge_rider_with_twowheeler()`** |
| | `traffic_dynamics.py` | `RollingEgoState`, ego-compensated `TrackBuffer`, trend classification, `EMAAttentionSmoother` |
| | `monocular_depth.py` | Lazy `Depth Anything V2 Small` FP16 wrapper & robust torso-median depth sampler |
| | `surround_memory.py` | `SurroundMemory360`, `WarningEngine` (3-tier hysteresis + cooldown), `filter_rider_focus()` |
| | `sector_hazard.py` | `5×2` sector-hazard baseline & SOTIF confidence multipliers |
| | `preannotate_gold_set.py` | Offline SOTA pre-annotation (`yolov8n` vs `yolo11x` vs `yolov8x-worldv2`) |
| **`evaluation/`** | `direction_metrics.py` | `CC`, `SIM`, `KL`, CoM error, `3×3` top-k hit, motion fusion |
| | `compare_focus_direction_variants.py` | 4-way comparison (`center`, `gazeahead`, `gazeahead_traj`, `gazeahead_traj_raft`) |
| | `build_blind_focus_review.py` | Leak-free randomized A/B blind review reel generator |
| | `profile_pipeline_latency.py` | Per-stage RTX 3090 latency profiler (`31.2 → 53.9 → 88.9 FPS` modes) |
| **`visualization/`** | `bev_renderer.py` | Pure NumPy/OpenCV Tesla-style BEV HUD + approximate 360° HUD (`render_surround_360_hud`) |
| | `run_traffic_tracker_demo.py` | Ego-compensated Indian-class tracker + heatmap demo |
| | `run_tesla_bev_demo.py` | Dual-mode BEV comparison (`Flat-Ground` vs `Depth Anything V2`) |
| | `run_surround_360_demo.py` | 360° memory + 3-tier warnings + Rider Focus Bubble comparison |
| **`models/` / `training/` / `data_utils/`** | `VODFusionModel`, `train.py`, `CachedVODDataset` | Stage-1 YOLOv8n + optical flow training & evaluation pipeline |

## Running Tests
All **`178` unit tests** in `tests/` are pure CPU/NumPy (no GPU or weight downloads required):
```bash
python -m unittest discover -s tests
```
