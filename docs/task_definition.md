# Task Definition: Rider Focus-Direction Prediction from Multi-Axis Helmet Cameras

> **Target Domain**: Unstructured, chaotic mixed traffic (Indian roads) viewed from a rider's helmet-mounted camera.  
> **Finalized objective**: Predict the **general direction the rider should focus on** — a smooth full-frame focus-direction distribution, **NOT** pinpoint vulnerable-object bounding boxes and **NOT** single fixation pixels. Built on established, reproducible CV/geometry methods (engineered for real-world ADAS/ARAS robustness and SOTIF-style failure awareness).

---

## 1. Why Standard Dashcam / Highway Formulations Fail Here

| Structured Dashcam Assumption | Reality on Indian Roads + Helmet Cam |
| :--- | :--- |
| Camera optical axis = vehicle heading (1-DoF planar motion) | **Multi-axis independent motion**: head yaw/pitch/roll, corner lean, shoulder checks, potholes, vibration |
| Marked lanes define an "ego-lane collision corridor" | **No lane discipline**: free space shifts continuously between filtering two-wheelers, autos, and parked obstacles |
| Closed-set COCO classes cover all road users | **Open-set actors**: auto-rickshaws, e-rickshaws, handcarts, stray dogs/cows, wide cargo, triple-riding motorcycles |
| Low overlap / clean illumination | **Extreme proximity & occlusion**, dense night high-beam glare, unlit pedestrians, motion blur |
| Motion is mostly longitudinal or perpendicular | **Omnidirectional & wrong-way traffic**: counter-flow scooters, diagonal cuts, sudden U-turns |

Naive optical-flow or TTC pipelines fire constant **false alarms during head turns/bumps** and miss **non-COCO / unlit moving hazards**.

---

## 2. Input / Output Specification

### Input
- Short RGB helmet-cam window $I_{t-k:t}$ (e.g., **`0.5–1.0 s` at `15 FPS`**).

### Explicit Geometric Intermediates (interpretable & reproducible)
1. **Multi-axis camera motion** via sparse `PyrLK` tracking + robust homography (`src/features/ego_motion_comp.py`):
   - `pan_px`, `tilt_px`, `tilt_jerk_px` (temporal pitch jerk), `roll_deg`, inlier ratio.
   - Separates **rider head turns / pothole shocks** from **world-frame object motion**.
2. **Ego-compensated residual motion** via `RAFT-Small` optical flow:
   - **Epipolar Sampson error** (fundamental-matrix residual) flags independently moving objects regardless of depth.
   - **8-DoF RANSAC homography residual** compensates the static background during head turns.
   - Residual motion is **class-agnostic**: it highlights auto-rickshaws, animals, handcarts, and unlit pedestrians even when closed-set detectors fail.
3. **Optional soft road-forward cue**: pavement-seam / vanishing-point corridor prior accounting for helmet-mount offset (measured `+0.97 pp` corridor-mass shift on a straight stretch).

### Primary Output: Smooth Focus-Direction Distribution
- A full-frame **smooth probability map** of where the rider's attention should be — covering the **road, mirrors/instruments, and the upper horizon** (the earlier `5×2` hazard grid missed `2/4` primary rider-attention points, e.g., mirror/instrument checks).
- Summarized into coarse **`3×3` directional bins** (`left / center / right` × `high / mid / low`).
- **NOT** closed-set bounding boxes and **NOT** exact fixation pixels — the task is *where to look*, not *what exactly is there*.

### SOTIF Disturbance / Reliability Flag
- `{steady, head_turn, severe_shake_or_bump, high_parallax, unreliable_fit}` — rule-based on the geometric intermediates above.
- Bumps/shake detected via **temporal jerk** `|tilt_t − tilt_{t−1}|` instead of raw tilt, removing false alarms from the steady downward mount angle (bump flags `51.6% → 8.2%`, **`−84%` false alarms**).
- Downstream consumers suppress or down-weight predictions on flagged frames instead of failing silently.

---

## 3. Evaluation & Annotation Protocol

### Leak-Free Splits & Stress Slices
- **Corpus**: `4,270` valid helmet-cam clips (**`~70` hours**, `2304×1296` @ `30 FPS`) across **`75` unique ride dates** (`Sep 2024 – Jan 2025`), spanning day and night/low-light riding.
- **Split by ride date** (`data/create_grouped_splits.py`): **`0` date overlap** across train (`2,999`) / val (`635`) / test (`636`).
- **`4` stress slices**: `steady_day`, `head_turn_or_shake`, `night_glare`, `dense_mixed_traffic`.

### Metrics (direction, not boxes)
- **Coarse `3×3` direction accuracy**: top-1 / top-2 bin hits.
- **Center-of-mass (CoM) error**: predicted vs. human-attended centroid, as **% of image diagonal**.
- **Distribution agreement**: correlation (`CC`), similarity (`SIM`), and `KL` divergence between predicted and reference heatmaps.
- **Temporal stability**: adjacent-frame `CC` and CoM jitter.

### Annotation: Span-Level CVAT Review (no boxes, no pixel clicking)
- Reviewers watch short loops (**`~4 s`**) with model overlays and give a **span-level verdict**: `direction matches` / `direction mismatch` / `unclear`.
- This matches task granularity — judging *direction* instead of forcing a single fixation pixel or drawing boxes.
- Pilot evidence: `GazeAhead` (BDD-A checkpoint) beat the frame-center baseline on **`3/4`** blind primary points (**`15.9%` vs `20.4%`** median diag error); assisted batch (`n=5`): `1` accepted, `3` moved, `1` confirmed without moving.

---

## 4. Roadmap

### Done
1. **`70`-hour corpus mining**: `PyrLK` telemetry on all `4,270` clips + `RAFT-Small` refinement of the top `100` active on-road candidates (`35m`, zero extra disk cache).
2. **Ego-motion compensation**: 8-DoF RANSAC homography + epipolar Sampson residual; flow-backend benchmark (`RAFT-Small` `2.6×` faster, `−39–40%` night warp error vs Farneback).
3. **Temporal-jerk bump detection** in `src/features/ego_motion_comp.py` (`−84%` false alarms).
4. **Rider-attention pilots**: blind + `GazeAhead`-assisted CVAT reviews, temporal heatmap overlays, and pavement-seam road-forward cue.

### Next
1. **Expand span-level CVAT reviews** across all `4` stress slices to build the direction-label evaluation set.
2. **Calibrate helmet-mount offset**: short parked calibration clip facing a distant eye-height landmark (overlays are currently uncalibrated for eye-to-camera parallax).
3. **Temporal smoothing + ablations**: smooth the focus distribution across frames and ablate **RGB-only vs. RGB+motion** inputs.