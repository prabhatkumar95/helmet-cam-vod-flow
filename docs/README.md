# Documentation, Architecture & Benchmarks

Detailed technical overview for **Helmet Cam VOD Flow**. For the short entry point, see the root [README.md](../README.md).

---

## 🏗️ Locked Architecture (Ego-Compensated Fused Tracks; `GazeAhead` = Optional Offline Research Branch)

Two deployment paths share one perception backbone (measured latencies in [realtime_latency_profile.md](experiments/realtime_latency_profile.md)):

- **Real-Time Production Path (`53.9 FPS` teacher / `88.9+ FPS` lightweight):** `PyrLK Homography + Fused/Distilled Detector + Rider Merge + ByteTrack + 160×90 Trajectory Focus Map + SurroundMemory360 + 3-Tier WarningEngine` (with optional `Depth Anything V2 Small` at stride 2–3).
- **Offline Attention-Prior Research Branch (`~22 FPS` amortized):** adds `GazeAhead` (`0.5 s` BDD-A forecast keyframes) blended `50/50` with the trajectory map (`adj_CC = 0.9941` in the 6-clip blind ablation).

```mermaid
flowchart LR
    V["Helmet-Cam RGB Stream<br/>(multi-axis shake / head turns)"] --> LK["Sparse PyrLK + RANSAC<br/>8-DoF Homography H & Epipolar F"]
    LK --> EGO["Rolling Ego State<br/>(15-frame window + temporal jerk)"]
    V --> D1["YOLO11x<br/>(dense COCO recall, night)"]
    V --> D2["YOLOWorld-X<br/>(auto_rickshaw, handcart, cow, dog)"]
    D1 --> FUSE["Class Fusion + Rider Merge<br/>(auto overrides, rider+bike union)"]
    D2 --> FUSE
    FUSE --> BT["ByteTrack + TrackBuffer<br/>(warped by PyrLK H)"]
    LK -->|"prev → curr H"| BT
    BT --> TRJ["Projected Trajectory Focus Map<br/>(160×90 EMA + upsample)"]
    TRJ --> OUT["Real-Time Path (53.9–88.9 FPS):<br/>SurroundMemory360 + Focus Bubble<br/>+ 3-Tier Calm Warnings"]
    EGO --> OUT
    V -.->|"optional / offline research branch only"| GA["GazeAhead<br/>(0.5 s BDD-A forecast keyframes)"]
    TRJ -.-> BLEND["50/50 GazeAhead × Trajectory Blend<br/>(research branch, ~22 FPS amortized)"]
    GA -.-> BLEND
    BLEND -.-> ROUT["Research Focus Map<br/>(adj_CC = 0.9941, 6-clip blind ablation)"]
```

> *Note:* Reliability-gated out-of-box `RAFT-Small` residual flow was tested as an optional 3rd branch and **intentionally dropped from the default path** after a 6-clip held-out `test` blind check showed `92.8%` identical top `3×3` bins, visually indistinguishable outputs, and `+13.6%` higher CoM jitter.

---

## 📊 Full Benchmark Summary

| Component / Experiment | Verified Result | Log |
|---|---|---|
| **Dataset & Leak-Free Splits** | **`4,270` valid clips / `70.0 h` / `75` ride dates** (`2,999 / 635 / 636`), **`0` date overlap** | [dataset_stratification.md](experiments/dataset_stratification.md) |
| **Full 70 h Disk-Free Mining** | `4,268 / 4,270` clips via `PyrLK` + `100` `RAFT-Small` candidates in **`35m 09s`**, `0 GB` cache | [full_corpus_mining.md](experiments/full_corpus_mining.md) |
| **Temporal-Jerk Bump Detection** | False bump flags **`51.6% → 8.2%` (`−84%`)** separating potholes from mount pitch | [ego_motion_compensation.md](experiments/ego_motion_compensation.md) |
| **Flow Backend Benchmark** | `RAFT-Small` **`60.6 FPS`** (`2.6×` vs Farneback, **`−39%` to `−40%`** night MAE); `PyrLK` **`190.7 FPS` CPU** | [flow_backend_comparison.md](experiments/flow_backend_comparison.md) |
| **5×2 Sector Baseline & Latency** | Alert rate **`70.2% → 6.0%` (`−91.5%`)**, **`47.55 ms` mean (`21.0 FPS` E2E)** | [sector_hazard_baseline.md](experiments/sector_hazard_baseline.md) |
| **SOTA Pre-Annotation & Fusion** | `yolo11x` **`+40.6%` boxes** (`+62%` night); `4,476` fused boxes, **`165` `auto_rickshaw`**, **`128` overrides** | [sota_preannotation.md](experiments/sota_preannotation.md) |
| **Indian-Class Tracker Fusion** | **`329` `auto_rickshaw` obs**, unique IDs **`401 → 352` (`−12.2%` fragmentation)** | [traffic_dynamics_prototype.md](experiments/traffic_dynamics_prototype.md) |
| **Ego-Compensated Trails** | False `crossing_in` **`−37.4%` (`head_turn`) / `−74.3%` (`night_glare`)**; false `parallel` **`−60.2%` / `−46.3%`** | [traffic_dynamics_prototype.md](experiments/traffic_dynamics_prototype.md) |
| **EMA Temporal Stability** | Adjacent-frame `CC` **`0.8523 → 0.9703`**, CoM jitter **`30.57 → 12.17 px` (`−60.2%`)** | [traffic_dynamics_prototype.md](experiments/traffic_dynamics_prototype.md) |
| **Locked Baseline (`gazeahead_traj`)** | `540` held-out `test` frames: **`adj_CC = 0.9941`**, CoM jitter **`8.52 px`** (`6/6` steadier than `+RAFT`) | [focus_direction_fusion_ablation.md](experiments/focus_direction_fusion_ablation.md) |
| **Real-Time Latency Profile** | `160×90` HM (`14.7×` faster): teacher **`53.9 FPS`**, lightweight **`88.9 FPS`** (`yolov8n`) | [realtime_latency_profile.md](experiments/realtime_latency_profile.md) |
| **Surround BEV + Rider Merge** | `60 s` dual mode (`Flat-Ground` vs `Depth Anything V2`), duplicate `person` **`2,782 → 371` (`−86.7%`)** | [tesla_bev_surround_hud.md](experiments/tesla_bev_surround_hud.md) |
| **360° Memory, Focus Bubble & Warnings** | `900` frames: **Tier-2 red alerts `3.8%`**; Rider Focus Bubble cuts clutter **`−55.6%` to `−77.8%`** | [surround_360_warnings.md](experiments/surround_360_warnings.md) |
| **Automated Test Suite** | **`178 / 178` unit tests passing** in `0.093s` | `tests/` |

---

## 🧪 Honest Negative Results (What Didn't Work & Why)

1. **Raw Farneback flow vs. RGB-only (Stage-1 ablation):** On 69 clips (`ablation_100_stride10_flow`), RGB-only (`0.8745 F1 / 0.9347 AUC`) beat uncompensated flow (`0.8731 F1 / 0.9163 AUC`) because head/road shake polluted the flow channel. → Led to ego-motion compensation.
2. **Static-box occupancy ≠ dynamic hazard:** Evaluating residual flow against static detector boxes gave `AUC = 0.470` (parked traffic counted positive while near-field zebra crossings spiked parallax). → Led to trajectory trend tags & focus-direction framing.
3. **Default `RAFT-Small` residual fusion:** Across `540` held-out `test` frames, gated `RAFT-Small` agreed with `gazeahead_traj` on the top `3×3` bin **`92.8%`** of the time, looked visually indistinguishable side-by-side, lowered `adj_CC` on `6/6` clips, and raised jitter **`+13.6%`** (`8.52 → 9.68 px`). → Dropped from the default path.

---

## 📂 All Docs
- [Task Definition](task_definition.md) — Multi-axis helmet-cam focus-direction I/O spec.
- [Project Overview](overview.md) — Running status summary and roadmap.
- [Demos Gallery](demos.md) — All 3 animated GIFs + reproduction commands.
- [Optical Flow Baselines](experiments/optical_flow_baselines.md) · [Rider-Attention CVAT & Road Reference](experiments/rider_attention_cvat.md)
