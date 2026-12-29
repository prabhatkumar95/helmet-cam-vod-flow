# Helmet Cam VOD Flow 🪖📹

## Overview
**Helmet Cam VOD Flow** is a modular framework for **Vulnerable Object Detection (VOD)** from helmet-mounted camera footage. The project focuses on improving the safety of vulnerable road users by combining state-of-the-art vision models (YOLO) with temporal motion features extracted via **Optical Flow**.

This repository manages the entire lifecycle of the project—from large-scale data analysis and stratified dataset sampling to modular model training and evaluation.

## 🎥 Demo: Ego-Compensated Traffic Dynamics & Focus Direction
![Ego-compensated Indian traffic-dynamics demo](docs/assets/traffic_dynamics_demo.gif)

*Fused `YOLO11x + YOLOWorld-X` (`auto_rickshaw` in magenta) + `ByteTrack` with `PyrLK` homography-compensated `1.5 s` trails (left) and EMA-smoothed focus-direction heatmap (right) across 3 held-out `test` clips (`head_turn`, `night_glare`, `dense_mixed`). See [traffic_dynamics_prototype.md](docs/experiments/traffic_dynamics_prototype.md).*

---

## 🚀 Current Status & Progress

### 🏗️ Workspace Setup
- [x] Hierarchical project structure established.
- [x] Comprehensive workspace rules defined in `GEMINI.md`.
- [x] Initialized Git repository with strict privacy rules (`.gitignore`).
- [x] Remote repository linked and initial baseline pushed.

### 📊 Data Engineering
- [x] **Video Analysis**: Processed 4,283 videos to extract brightness, movement (Optical Flow), and traffic density (YOLO).
- [x] **Stratified Sampling**: Implemented a nested subsetting strategy (100 -> 500 -> Full).
- [x] **Dataset Splits**: Generated diverse Train/Val/Test splits for 100 and 500 video subsets.
- [x] **EDA**: Completed initial statistical analysis and consistency verification in Jupyter.

### 🧠 Model & Features
- [x] Implement robust Optical Flow feature extraction and caching pipeline (subset `100` complete: 99 valid videos, 86,525 frame/flow pairs).
- [x] Implement `CachedVODDataset` for efficient PyTorch data loading.
- [x] Define baseline model architecture for VOD (`VODFusionModel` using YOLOv8n P5 backbone + `FlowEncoder`).
- [x] Initialize training & evaluation pipeline (`train.py`, `evaluate.py`, YOLOv8n VRU pseudo-labeling; 2-epoch smoke test **0.8657 F1 / 0.9121 AUC**).
- [x] Completed controlled 10-epoch ablation (`ablation_100_stride10_flow` vs `rgb`): RGB-only (**0.8745 F1 / 0.9347 AUC**) outperformed raw Farneback flow (**0.8731 F1 / 0.9163 AUC**); both overfit after ep 1–2 on 69 videos.
- [x] Reframed project objective around **multi-axis helmet-cam + unstructured Indian mixed traffic** ([docs/task_definition.md](docs/task_definition.md)).
- [x] Prototyped **8-DoF RANSAC homography ego-motion compensation** ([ego_motion_compensation.md](docs/experiments/ego_motion_compensation.md)): up to `+93%` background suppression on head turns & `+72%` vs `+14%` (median) on speed-breaker pitch.
- [x] Added **Fundamental-matrix epipolar Sampson residual** + **ego-bike mask** (`bump_morning`: `16.49 px` homography → `0.62 px` epipolar) and **leak-free ride-date-grouped splits** (`data/create_grouped_splits.py`: `0` date overlap across `75` dates, `4,270` valid clips).
- [x] Benchmarked **Farneback vs. PyrLK vs. RAFT-Small vs. RAFT-Large** ([flow_backend_comparison.md](docs/experiments/flow_backend_comparison.md)): `RAFT-Small` is **`2.6×` faster** (`60.6 FPS`) with **`-39%` to `-40%` night warp error**, while `PyrLK` matches ego-motion consensus at **`190.7 FPS` on CPU**.
- [x] Completed **full 4,270-clip (70h) disk-free two-stage mining** ([full_corpus_mining.md](docs/experiments/full_corpus_mining.md)): `4,268` OK in `35m 09s`, `100` active on-road `RAFT-Small` candidates refined (`26/26` unit tests passing).
- [x] Added **temporal-jerk bump detection** (`51.6% → 8.2%` bump flags, **`-84%` false alarms**; `28/28` unit tests passing) and rendered **`RAFT-Small` (FP16) + `PyrLK` 5-slice demo video** (`18.38 ms/pair`, **`54.4 FPS` combined**).
- [x] Evaluated **5×2 sector-hazard baseline + E2E latency** on `20` held-out `test` clips ([sector_hazard_baseline.md](docs/experiments/sector_hazard_baseline.md)): alert rate **`70.2% → 6.0%`** (`-91.5%`), **`47.55 ms` mean (`21.0 FPS` E2E)**, **`32/32` unit tests passing**.
- [x] Ran **SOTA pre-annotation (`yolo11x` + open-vocab `yolov8x-worldv2`)** on `300` held-out `test` frames ([sota_preannotation.md](docs/experiments/sota_preannotation.md)): **`+40.6%` boxes** (`+62%` at night!) and **`201` non-COCO Indian-road actors** (`tuk tuk`, `auto rickshaw`, `handcart`, `dog`, `e-rickshaw`).
- [x] Fused clean silver manifest (`4,476` boxes, `165` `auto_rickshaw`, **`128` mislabeled COCO overrides**; **`35/35` unit tests**) + exported `verify_sheet.csv` & 20-clip contact sheet; confirmed static-box occupancy ≠ dynamic hazard (`AUC=0.470`, motivating human-verified dynamic hazard labels).
- [x] Completed **rider-attention CVAT pilots + `GazeAhead` temporal overlays + pavement-seam road-forward cue** ([rider_attention_cvat.md](docs/experiments/rider_attention_cvat.md)): `GazeAhead` beat frame center on `3/4` blind primary points (`15.9%` vs `20.4%` diag error); assisted batch (`n=5`): `1` accepted, `3` moved, `1` confirmed without moving; road cue shifted straight-stretch corridor mass by `+0.97 pp` (`16.1 px` median peak shift).
- [x] Locked **general focus-direction task spec** ([task_definition.md](docs/task_definition.md)) + ran **3-way directional comparison** (`Center` vs `GazeAhead` vs `GazeAhead + RAFT Motion`; `53/53` unit tests passing in `0.104s`).
- [x] Built **long-term traffic-dynamics prototype** (`YOLO11x + ByteTrack` + rolling `PyrLK` ego state + EMA focus-direction heatmap, [traffic_dynamics_prototype.md](docs/experiments/traffic_dynamics_prototype.md)): EMA lifted adjacent-frame `CC` **`0.8509 → 0.9680`** and cut CoM jitter **`30.05 → 12.64 px` (`−57.9%`)** across `3 × 10 s` held-out test clips.
- [x] Fused **`yolov8x-worldv2` Indian classes into `ByteTrack`** (`src/features/fused_tracker.py`, `--fuse-indian-classes`): **`329` `auto_rickshaw` tracked obs**, unique IDs **`401 → 352` (`−12.2%` fragmentation)**.
- [x] Added **ego-compensated `TrackBuffer` trails** (`--ego-comp-tracks`, `PyrLK` homography warp + `1.5 s` trails + top-6 salient labels): cut false `crossing_in` **`−37.4%` (`head_turn`) / `−74.3%` (`night_glare`)**, false `parallel` **`−60.2%` / `−46.3%`**, EMA `adj_CC` **`0.9703`**, CoM jitter **`12.17 px` (`−60.2%` vs raw)**.
- [x] Completed **focus-direction fusion ablation & 6-clip held-out `test` blind check** ([focus_direction_fusion_ablation.md](docs/experiments/focus_direction_fusion_ablation.md)): locked **`GazeAhead + ego-compensated fused tracks`** (`adj_CC=0.9941`, jitter `8.52 px`); dropped gated `RAFT-Small` from default path (`92.8%` identical top bin, visually indistinguishable, **`+13.6%` jitter**, `6/6` lower `adj_CC`); **`133/133` unit tests passing**.

---

## 📂 Project Structure

- **`data/`**: Video analysis/splitting scripts (`analyze_videos.py`, `create_splits.py`), `environment.yml`, and gitignored large assets (`video_stats.csv`, `dataset_splits/`, `cache/`, `yolov8n.pt`).
- **`src/`**: Modular Python package (`data_utils`, `features`, `models`, `training`, `evaluation`, `visualization`, `utils`).
- **`config/`**: Centralized YAML configurations (`base/default.yaml`, `experiments/`).
- **`docs/`**: Hierarchical documentation (`overview.md`, `experiments/`).
- **`notebooks/`**: Exploratory Data Analysis (`eda/`), prototypes (`prototypes/`), and evaluation (`analysis/`).
- **`scripts/`**: Batch processing and automation scripts.
- **`weights/` & `runs/`**: Model checkpoints and experiment logs (ignored by Git).
- **`GEMINI.md`**: Project-specific engineering and documentation rules.

---

## 🗺️ Future Plans
1. **Task Reframing (Indian Mixed Traffic + Multi-Axis Helmet Cam)**: Define a non-lane, class-agnostic dynamic hazard / ego-compensated motion task in `docs/task_definition.md`.
2. **Leak-Free Splitting**: Switch `data/create_splits.py` to group by ride date (`75` unique dates) instead of individual clips.
3. **Ego-Motion Compensation**: Prototype RANSAC homography / rotation-compensated residual flow on steady day, night glare, high shake, and dense mixed-traffic clips.
4. **Gold Stress-Test Set**: Curate a small human-verified evaluation set across hard Indian-road slices.

---

## 🛠️ Getting Started
```bash
conda activate helmet_cam_data   # or: make setup
python src/training/train.py --config config/base/default.yaml
```
Refer to `GEMINI.md` for workspace standards.
