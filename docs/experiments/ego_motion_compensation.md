# Experiment Log: Multi-Axis Ego-Motion Compensation Prototype (Indian Roads)
**Date**: 2026-12-27

## Goal
Test whether **8-DoF RANSAC homography** ego-motion compensation isolates independently moving road users better than raw Farneback flow and 2-DoF median subtraction across diverse Indian-road helmet-cam clips — and inspect failure modes visually before committing to a full pipeline.

## Methodology
- **Code**: [ego_motion_comp.py](../../src/features/ego_motion_comp.py), [plot_ego_comp_demo.py](../../src/visualization/plot_ego_comp_demo.py)
- **Data**: 4 clips from `data/cache/100/`, 30 evenly sampled frame pairs each (`120` pairs total).
- **Outputs**: `runs/ego_comp_demo/ego_comp_4clip_grid.png` and `runs/ego_comp_demo/summary.json` (gitignored).

## Quantitative Results (30-pair average per clip)
| Clip Label | Raw Median Flow | Median-Subtracted (2-DoF) | RANSAC Homography (8-DoF) | Avg Inliers | Disturbance Flags |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `steady_day_traffic` | 1.44 px | 0.41 px (`+71.6%`) | **0.26 px (`+82.0%`)** | 0.84 | 29 steady, 1 head_turn |
| `high_motion_day` | 8.75 px | 7.03 px (`+19.6%`) | **6.53 px (`+25.4%`)** | 0.42 | 12 steady, 11 shake/bump, 7 unreliable |
| `high_motion_night`* | 5.11 px | 4.16 px (`+18.6%`) | **2.85 px (`+44.2%`)** | 0.55 | 23 steady, 6 shake/bump, 1 unreliable |
| `night_traffic`* | 2.44 px | 1.26 px (`+48.2%`) | **1.22 px (`+49.8%`)** | 0.83 | 28 steady, 2 unreliable |

*\*Visual check revealed these clips were actually shaded morning commutes (`08:29 AM`, `07:33 AM`), not true night.*

## Key Visual Findings & Failure Modes
1. **Strong win on head turns & ramps**:
   - On `steady_day_traffic (f=609)` with `pan=+17.1 px`, homography suppressed background flow by **`+93%`** (`15.69 → 1.12 px`) and cleanly isolated an **auto-rickshaw missed by YOLOv8n** (`sector=1.00`).
   - On `high_motion_night (f=203)` hitting a speed breaker (`tilt=+21.5 px`), homography suppressed **`+72%`** (`11.40 → 3.24 px`) vs. only **`+14%`** for 2-DoF median (`5×` stronger).
2. **Failure mode — 3D forward-translation parallax**:
   - On `high_motion_day (f=667)`, a single 2D homography locked onto the distant bus/buildings while the close road/median produced strong residual flow. Crucially, the SOTIF reliability flag caught this automatically (`inlier_ratio=0.29 → unreliable_fit`).
   - On `night_traffic (f=754)`, close-range parallax lit up the nearby car ahead during a `pan=-9.4 px` turn.
   - **Fix**: Move beyond single planar homography to **epipolar / fundamental-matrix gating, dual-plane (road + background), or depth-aware ego-flow** (using monocular depth).
3. **Ego-vehicle self-masking needed**: The rider's own handlebar/mirror appears at the bottom edge of frames and caused both spurious residual flow and a false YOLOv8n detection (`moto 0.45`).
4. **Lighting-bucket bug discovered**: Median-splitting `avg_brightness` (~`111.8`) mislabels shaded/overcast morning rides as `night_or_dark`. Switch to an explicit brightness threshold (and/or frame timestamp sanity check) before building the `night_glare` stress slice.
