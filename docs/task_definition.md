# Task Definition: Multi-Axis Ego-Compensated Dynamic Hazard Estimation for Helmet-Mounted Cameras

> **Target Domain**: Unstructured, chaotic mixed traffic (Indian roads) viewed from a rider's helmet-mounted camera.  
> **Focus**: Novel **Input / Output & evaluation formulation** built on established, reproducible CV/geometry methods (engineered for real-world ADAS/ARAS robustness and SOTIF-style failure awareness).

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

## 2. Proposed Input / Output Specification

### Input
- Short RGB video window $I_{t-k:t}$ from a helmet-mounted camera (e.g., $T \in [4, 16]$ frames at `15 FPS`, $\approx 0.25\text{–}1.0\,\text{s}$).

### Explicit Geometric Intermediates (Interpretable)
1. **Multi-axis camera disturbance state** $c_t$:
   - Frame-to-frame rotation/translation estimate (`pan_px`, `tilt_px`, `roll_deg`, `scale_change`, `ransac_inlier_ratio`).
   - Separates **rider head turn / pothole shock** from **world-frame object motion**.
2. **Ego-compensated residual flow field**:
   $$\mathbf{r}_t(x, y) = \mathbf{f}_t(x, y) - \mathbf{f}^{\text{ego}}_t(x, y)$$
   where $\mathbf{f}^{\text{ego}}$ is estimated via robust multi-axis background alignment (RANSAC homography / affine / future rotation-compensated VO). Because $\mathbf{r}_t$ is **class-agnostic**, it highlights moving auto-rickshaws, animals, handcarts, and unlit pedestrians even when closed-set detectors fail.

### Primary Outputs
1. **Spatial Dynamic-Hazard Sectors** *(lane-free)*:
   - Coarse forward egocentric grid (e.g., `5` azimuth bins: *far-left, left, center, right, far-right* × `2` vertical/range bands: *near, mid*).
   - Per sector:
     - `hazard_motion_score` $\in [0, 1]$ *(magnitude of world-moving residual mass)*
     - `motion_tag` $\in \{\text{none}, \text{parallel}, \text{crossing\_in}, \text{approaching/oncoming}\}$
2. **Best-Effort Actor Overlay** *(when RGB detector succeeds)*:
   - `(bbox, class_or_unknown_moving, ego_comp_velocity, conflict_risk)` — associates detector boxes with $\mathbf{r}_t$ and retains high-energy **unclassified moving blobs**.
3. **Frame Reliability / SOTIF Disturbance Flag**:
   - `{steady, head_turn, severe_shake_or_bump, low_light_glare}` — flags known triggering conditions so downstream warnings can suppress false positives or lower confidence instead of behaving silently.

---

## 3. Dataset & Leak-Free Evaluation Protocol

- **Corpus**: `4,283` helmet-cam clips (**`70.0` hours**, `2304×1296` @ `30 FPS`) across **`75` unique ride dates** (`Sep 2024 – Jan 2025`), heavily representing both **day and night/low-light** Indian riding.
- **Anti-leakage split rule**: Always split by **ride date** (`GroupKFold` / grouped split), never by individual clip. *(Audit of the earlier `100` clip split found `13/16` test dates and `10/14` val dates overlapping with `train`.)*
- **Stress-test evaluation slices**:
  1. `steady_day` — clean baseline
  2. `head_turn_or_shake` — false-alarm suppression test (does ego-compensation quiet background motion?)
  3. `night_glare` — degraded-light recall & reliability-flag test
  4. `dense_mixed_traffic` — occlusion, non-COCO actors, and counter-flow test
- **Ground truth strategy**:
  - Weak / geometric supervision for training & large-scale event mining (stronger offline detector + tracker + ego-compensated flow residuals).
  - **Small human-verified gold test set** (`~40–50` curated hard clips across the 4 slices) for honest final reporting — never rely on self-distilled `YOLOv8n` labels alone.

---

## 4. Roadmap
1. **Stage A (Current)**: Prototype & visually verify **multi-axis RANSAC-homography ego-motion compensation** vs. raw & median-subtracted Farneback flow across day, night, high-movement, and high-traffic clips.
2. **Stage B**: Switch `data/create_splits.py` to **ride-date-grouped splitting** and mine candidate stress-test clips (`head_turn`, `shake`, `night_glare`, `dense_traffic`).
3. **Stage C**: Implement sector-based hazard output + disturbance classifier and benchmark **false-alarm reduction** and **runtime (FPS/latency)** on RTX 3090.
4. **Stage D**: Curate gold human-verified test slice and produce an end-to-end portfolio demo video (*raw flow → ego-compensated residual → hazard sectors + disturbance flag*).
