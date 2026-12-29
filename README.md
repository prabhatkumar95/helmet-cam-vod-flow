# Helmet Cam VOD Flow 🪖📹

**Rider Focus-Direction Prediction & Ego-Compensated Traffic Dynamics for Unstructured Indian Mixed Traffic.**

Most ADAS perception pipelines assume a fixed windshield camera and structured lane markings. This project tackles the opposite regime: **70 hours of real-world multi-axis helmet-mounted camera footage** (`4,270` valid clips across `75` unique ride dates) through chaotic Indian traffic — separating **rider head motion, bumps, and nodding** from **actual surrounding traffic dynamics** to output a calm, smooth **general focus-direction distribution** with SOTIF-style disturbance flags.

---

## 🎥 Demos

### 1. Approximate 360° Rider Surround HUD + Calm 3-Tier Warnings
![Approximate 360° Rider Surround HUD with 3-tier warnings](docs/assets/surround_360_demo.gif)

*Ego-centered approximate 360° surround view across 4 held-out `test` clips (`60 s`, `4 × 15 s`, merged rider+two-wheeler units + `Depth Anything V2 Small`): solid icons inside the bright forward cone are live detections; translucent fading ghosts represent decaying temporal memory rotated by `PyrLK` head-yaw. Calm 3-tier warnings fire active red alerts on only **`3.8%`** of frames. See [surround_360_warnings.md](docs/experiments/surround_360_warnings.md).*

### 2. Tesla-Style Rider Surround BEV (Fast Flat-Ground vs. Depth Anything V2)
![Tesla-style BEV Rider Surround HUD comparison](docs/assets/tesla_bev_compare.gif)

*3-pane comparison across 4 held-out `test` clips (`steady_day`, `head_turn`, `night_glare`, `dense_mixed`): Helmet-Cam RGB (left) · Fast flat-ground BEV (`53.9 FPS`, middle) · `Depth Anything V2 Small` BEV (right). Stylized icons include yellow-striped **auto-rickshaws**, motorcycles, cars, trucks/buses, and pedestrians with motion-intent halos and an EMA-steered ego focus ribbon. See [tesla_bev_surround_hud.md](docs/experiments/tesla_bev_surround_hud.md).*

### 3. Ego-Compensated Traffic Dynamics & Focus Direction
![Ego-compensated Indian traffic-dynamics demo](docs/assets/traffic_dynamics_demo.gif)

*Left: Fused `YOLO11x + YOLOWorld-X` (`auto_rickshaw` in magenta) + `ByteTrack` with `PyrLK` homography-compensated `1.5 s` trails & top-6 salient motion tags. Right: EMA-smoothed focus-direction heatmap. Shown across 3 held-out `test` clips (`head_turn`, `night_glare`, `dense_mixed`).*

---

## 🏗️ Locked Architecture (`GazeAhead + Ego-Compensated Fused Tracks`)

```mermaid
flowchart LR
    V["Helmet-Cam RGB Stream<br/>(multi-axis shake / head turns)"] --> LK["Sparse PyrLK + RANSAC<br/>8-DoF Homography H & Epipolar F"]
    LK --> EGO["Rolling Ego State<br/>(15-frame window + temporal jerk)"]
    V --> D1["YOLO11x<br/>(dense COCO recall, night)"]
    V --> D2["YOLOWorld-X<br/>(auto_rickshaw, handcart, cow, dog)"]
    D1 --> FUSE["Silver-Style Class Fusion<br/>(Indian overrides)"]
    D2 --> FUSE
    FUSE --> BT["ByteTrack + TrackBuffer<br/>(warped by PyrLK H)"]
    LK -->|"prev → curr H"| BT
    BT --> TRJ["Projected Trajectory Heatmap<br/>(approaching / crossing_in salience)"]
    V --> GA["GazeAhead<br/>(0.5 s forecast attention prior)"]
    TRJ --> BLEND["Focus-Direction Blend"]
    GA --> BLEND
    BLEND --> EMA["EMAAttentionSmoother<br/>(alpha = 0.35)"]
    EMA --> OUT["Smooth Full-Frame Focus Map<br/>+ 3×3 Coarse Bin + Ego Regime"]
    EGO --> OUT
```

> *Note:* Reliability-gated out-of-box `RAFT-Small` residual flow was tested as an optional 3rd branch and **intentionally dropped from the default path** after a 6-clip held-out `test` blind check showed `92.8%` identical top `3×3` bins, visually indistinguishable outputs, and `+13.6%` higher CoM jitter.

---

## 📊 Unified Benchmark Summary

| Component / Experiment | Verified Result | Source |
|---|---|---|
| **Dataset & Leak-Free Splits** | **`4,270` valid clips / `70.0 h` / `75` ride dates** (`2,999 / 635 / 636`), **`0` date overlap** | [dataset_stratification.md](docs/experiments/dataset_stratification.md) |
| **Full 70 h Disk-Free Mining** | `4,268 / 4,270` clips scanned via `PyrLK` + `100` `RAFT-Small` candidates in **`35m 09s`**, `0 GB` extra cache | [full_corpus_mining.md](docs/experiments/full_corpus_mining.md) |
| **Temporal-Jerk Bump Detection** | False bump flags **`51.6% → 8.2%` (`−84%`)** separating potholes from mount pitch | [ego_motion_compensation.md](docs/experiments/ego_motion_compensation.md) |
| **Flow Backend Benchmark** | `RAFT-Small` **`60.6 FPS`** (`2.6×` vs Farneback, **`−39%` to `−40%`** night warp MAE); `PyrLK` **`190.7 FPS` CPU** | [flow_backend_comparison.md](docs/experiments/flow_backend_comparison.md) |
| **5×2 Sector Baseline & E2E Latency** | Alert rate **`70.2% → 6.0%` (`−91.5%`)**, **`47.55 ms` mean (`21.0 FPS` E2E)** | [sector_hazard_baseline.md](docs/experiments/sector_hazard_baseline.md) |
| **SOTA Pre-Annotation & Fusion** | `yolo11x` **`+40.6%` boxes** (`+62%` night); `4,476` fused boxes, **`165` `auto_rickshaw`**, **`128` COCO overrides** | [sota_preannotation.md](docs/experiments/sota_preannotation.md) |
| **Indian-Class Tracker Fusion** | **`329` `auto_rickshaw` tracked obs**, unique IDs **`401 → 352` (`−12.2%` fragmentation)** | [traffic_dynamics_prototype.md](docs/experiments/traffic_dynamics_prototype.md) |
| **Ego-Compensated `TrackBuffer` Trails** | False `crossing_in` **`−37.4%` (`head_turn`) / `−74.3%` (`night_glare`)**; false `parallel` **`−60.2%` / `−46.3%`** | [traffic_dynamics_prototype.md](docs/experiments/traffic_dynamics_prototype.md) |
| **EMA Temporal Stability** | Adjacent-frame `CC` **`0.8523 → 0.9703`**, CoM jitter **`30.57 → 12.17 px` (`−60.2%`)** | [traffic_dynamics_prototype.md](docs/experiments/traffic_dynamics_prototype.md) |
| **Locked Baseline (`gazeahead_traj`)** | `540` held-out `test` frames: **`adj_CC = 0.9941`**, CoM jitter **`8.52 px`** (`6/6` steadier than `+RAFT`) | [focus_direction_fusion_ablation.md](docs/experiments/focus_direction_fusion_ablation.md) |
| **Real-Time Latency Profile** | `160×90` HM (`14.7×` faster): teacher **`53.9 FPS`** (`world` stride-3), lightweight **`88.9 FPS`** (`yolov8n`) | [realtime_latency_profile.md](docs/experiments/realtime_latency_profile.md) |
| **Tesla-Style BEV Surround HUD** | `60 s` (`4 × 15 s`) dual mode (`Flat-Ground` vs `Depth Anything V2`), **`665` `auto_rickshaw` obs**, **`−86.7%` duplicate `person` tracks** | [tesla_bev_surround_hud.md](docs/experiments/tesla_bev_surround_hud.md) |
| **360° Memory & 3-Tier Warnings** | `900` frames: Tier-0 `47.7%`, Tier-1 amber `48.6%`, **Tier-2 red alerts only `3.8%`** (`43.97s` wall time) | [surround_360_warnings.md](docs/experiments/surround_360_warnings.md) |
| **Automated Test Suite** | **`174 / 174` unit tests passing** in `0.090s` (`python -m unittest discover -s tests`) | `tests/` |

---

## 🧪 Honest Negative Results (What Didn't Work & Why)

1. **Raw Farneback flow vs. RGB-only (Stage-1 ablation):** On 69 clips (`ablation_100_stride10_flow`), RGB-only (`0.8745 F1 / 0.9347 AUC`) outperformed raw uncompensated flow (`0.8731 F1 / 0.9163 AUC`) because head/road shake polluted the flow channel. → Motivated ego-motion compensation.
2. **Static-box occupancy ≠ dynamic hazard:** Evaluating residual flow against static detector boxes gave `AUC = 0.470` because parked/stopped traffic is labeled positive while near-field zebra crossings create parallax spikes. → Motivated trajectory-based trend tags & focus-direction framing.
3. **Default `RAFT-Small` residual fusion:** Across `540` held-out `test` frames, reliability-gated `RAFT-Small` agreed with `gazeahead_traj` on the top `3×3` bin **`92.8%`** of the time, looked visually indistinguishable side-by-side, lowered `adj_CC` on `6/6` clips, and raised jitter **`+13.6%`** (`8.52 → 9.68 px`). → Dropped from the default path; kept optional for untracked obstacles.

---

## 📂 Experiment & Doc Index
- [Task Definition](docs/task_definition.md) — Multi-axis helmet-cam focus-direction I/O spec.
- [Dataset Stratification & Grouped Splits](docs/experiments/dataset_stratification.md) — Leak-free ride-date grouping & true-hour night audit.
- [Ego-Motion Compensation](docs/experiments/ego_motion_compensation.md) — 8-DoF homography, Sampson residual, and temporal-jerk bump detection.
- [Flow Backend Comparison](docs/experiments/flow_backend_comparison.md) — Farneback vs. PyrLK vs. RAFT-Small / RAFT-Large.
- [Full 70 h Corpus Mining](docs/experiments/full_corpus_mining.md) — Disk-free two-stage mining telemetry.
- [5×2 Sector-Hazard Baseline](docs/experiments/sector_hazard_baseline.md) — Alert-rate suppression & E2E latency breakdown.
- [SOTA Pre-Annotation & Silver Fusion](docs/experiments/sota_preannotation.md) — `yolo11x` + `yolov8x-worldv2` fusion & ROC sweep.
- [Rider-Attention CVAT & Road Reference](docs/experiments/rider_attention_cvat.md) — Blind/assisted CVAT pilots & pavement-seam cue.
- [Traffic-Dynamics Prototype](docs/experiments/traffic_dynamics_prototype.md) — Rolling ego state, Indian-class `ByteTrack`, ego-compensated trails & EMA lift.
- [Focus-Direction Fusion Ablation](docs/experiments/focus_direction_fusion_ablation.md) — 4-way val pilot + 6-clip held-out `test` blind check locking `gazeahead_traj`.
- [Real-Time Latency Profile](docs/experiments/realtime_latency_profile.md) — Per-stage RTX 3090 profiling (`14.7×` heatmap speedup; `53.9–88.9 FPS` modes).
- [Tesla-Style BEV Surround HUD](docs/experiments/tesla_bev_surround_hud.md) — Dual-mode dark-mode BEV (`Fast Flat-Ground` vs `Depth Anything V2 Small`) across 4 held-out `test` clips.
- [360° Memory & 3-Tier Warnings](docs/experiments/surround_360_warnings.md) — Decaying ghost memory ring rotated by `PyrLK` head-yaw + hysteresis warning engine (`3.8%` Tier-2 alert rate).

---

## 🗂️ Repository Structure

- **`data/`** — Video analysis & leak-free grouped split scripts (`create_grouped_splits.py`, `environment.yml`). Large/private assets gitignored.
- **`src/`** — Modular Python package (`data_utils`, `features`, `models`, `training`, `evaluation`, `visualization`, `utils`).
- **`tests/`** — `160` pure-unit tests covering geometry, ego compensation, mining, direction metrics, traffic dynamics, fused tracking, rider merging, BEV rendering, depth sampling, and fusion gating.
- **`config/`** — Centralized YAML configs (`base/default.yaml`).
- **`docs/`** — Architecture, task spec, experiment logs, and committed portfolio GIF (`docs/assets/`).
- **`weights/` & `runs/`** — Checkpoints, generated clips, and metrics (gitignored for strict privacy).

---

## 🛠️ Quick Start
```bash
conda activate helmet_cam_data
python -m unittest discover -s tests
python src/visualization/run_traffic_tracker_demo.py --clip-seconds 10 --fuse-indian-classes --ego-comp-tracks
```
Refer to [GEMINI.md](GEMINI.md) for workspace engineering and privacy standards.
