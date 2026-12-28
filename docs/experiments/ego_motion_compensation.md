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

---

## Iteration 2: Fundamental-Matrix Epipolar Sampson Residual + Ego-Bike Mask
**Date**: 2026-12-27

Added vectorized **Sampson epipolar error** (`cv2.findFundamentalMat(..., FM_RANSAC)`) + bottom-12% **ego-bike self-mask** to [ego_motion_comp.py](../../src/features/ego_motion_comp.py) and tested on 4 clips including a **true night clip** (`14-Sep-2024 05:44 AM`, `avg_brightness=43.0`).
- **Output**: `runs/ego_comp_demo/ego_comp_epipolar_grid.png` and `runs/ego_comp_demo/summary_epipolar.json` (gitignored).

### Quantitative Results (30-pair average per clip)
| Clip | Raw Median Flow | Median (2-DoF) | Homography (8-DoF) | Epipolar Sampson |
| :--- | ---: | ---: | ---: | ---: |
| `head_turn_day` (`h=08`, `br=112.9`) | 1.47 px | 0.40 px | 0.25 px (`inl=0.84`) | **0.17 px (`inl=0.93`)** |
| `high_parallax_day` (`h=15`, `br=121.1`) | 9.37 px | 7.41 px | 5.32 px (`inl=0.42`) | **0.66 px (`inl=0.69`)** |
| `bump_morning` (`h=08`, `br=105.5`) | 5.62 px | 4.41 px | 2.69 px (`inl=0.55`) | **0.46 px (`inl=0.77`)** |
| `true_night` (`h=05`, `br=43.0`) | 0.38 px | 0.37 px | 0.46 px (`inl=0.75`) | **0.22 px (`inl=0.86`)** |

### Key Learnings
1. **Homography and Epipolar are complementary**:
   - On **speed-breaker / 3D parallax** (`bump_morning f=377`), Homography collapsed (`16.84 → 16.49 px`, `inl=0.31`), while **Epipolar dropped to `0.62 px` (`+96%`, `inl=0.70`)**.
   - On **pure head turns** (`head_turn_day f=609`, `pan=+17.1 px`), **Homography** cleanly isolates the moving yellow auto-rickshaw missed by YOLO, whereas **Epipolar** suffers classic pure-rotation degeneracy (suppressing almost everything).
2. **Ego-mask tuning**: At 12%, the rider's own handlebar/mirror still pokes into the bottom-center during bumps (`bump_morning f=377`) and caused a false `person 0.36` YOLO box on `true_night f=261`. Increase/customize mask height per camera mount.
3. **Farneback failure limits**: Farneback breaks on `>25 px` close curb motion (`high_parallax_day f=667`) and headlight-cone flicker (`true_night f=261`) — strong motivation to test a learned flow model (`RAFT`/`NeuFlow`) or sparse tracking on hard clips.

### True-Night Brightness Audit (`data/video_stats.csv`, `4,270` valid clips)
- `night` (`19–05`): `671` clips (`15.7%`), brightness `p25=59.0`, `median=67.9`, `p75=75.2`, `max=103.3`.
- `twilight` (`06, 18`): `570` clips (`13.3%`), brightness `p25=78.9`, `median=96.8`, `p75=108.3`, `max=132.5`.
- `day` (`07–17`): `3,029` clips (`70.9%`), brightness `p25=108.1`, `median=116.6`, `p75=121.9`, `max=175.9`.
- Old median split (`< 111.8`) mislabeled `2,132` clips (`49.9%`) as night/dark (only `31.5%` were actual hours `19–05`). Using recording hour directly (with `avg_brightness < 70` fallback) fixes this in [create_grouped_splits.py](../../data/create_grouped_splits.py).

---

## Iteration 3: Temporal-Jerk Bump Detection & `RAFT-Small` + `PyrLK` Demo Video
**Date**: 2026-12-28

1. **Temporal-jerk bump detection** ([ego_motion_comp.py](../../src/features/ego_motion_comp.py)): Added optional `prev_tilt_px` & `tilt_jerk_thresh=12.0` to `classify_disturbance` and `compute_ego_compensated_flow` (100% backwards-compatible; `tests/test_ego_motion_comp.py`: `20` tests, full suite: **`28 / 28` passing in `0.074s`**).
2. **Disk-free 5-slice demo video** ([render_raft_demo_video.py](../../src/visualization/render_raft_demo_video.py)): Rendered `runs/ego_comp_demo/indian_raft_pyrlk_demo.mp4` (`450` frames, `30.0s`, `1280×760` @ `15 FPS`, fixed non-clipping banner) directly from raw `.mp4`s in `runs/full_mining/raft_refined_candidates.json` using **Stage 1 `PyrLK` (CPU)** + **Stage 2 `RAFT-Small` (FP16 GPU)**.

### Verified Metrics (`450` active riding frames across 5 mined slices)
- **Latency**: `PyrLK = 5.07 ms` (`197 FPS` CPU) + `RAFT-Small (FP16) = 13.31 ms` (`75 FPS` GPU) → **`18.38 ms / pair` (`54.4 FPS` combined)** on RTX 3090.
- **Bump false-alarm reduction**:
  - Old raw `abs(tilt_px) >= 10`: **`232 / 450` (`51.6%`)** flagged as `severe_shake_or_bump`
  - New **temporal jerk `|tilt_t - tilt_{t-1}| >= 12`**: **`37 / 450` (`8.2%`)** — **`-84%` fewer false bump alarms** from steady downward helmet mount pitch.
- **Visual preview**: `runs/ego_comp_demo/raft_demo_preview.png` (highlights BMTC bus overtake, left-edge car cut-in caught by both `PyrLK` & Epipolar, and `9:17 PM` held-out `test` flyover night traffic with `F_inl=0.98`).
