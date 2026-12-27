# Experiment Log: Full 4,270-Clip (70-Hour) Disk-Free Mining (`PyrLK` + `RAFT-Small`)
**Date**: 2026-12-27

## Goal
Scan the **entire leak-free ride-date-grouped corpus (`4,270` clips, `70.0` hours)** directly from raw `.mp4` videos (**zero extra disk cache**) to characterize multi-axis helmet-cam motion across Indian roads and mine the top **100 active on-road stress-test candidates** for our gold evaluation set.

## Methodology
- **Script**: [mine_full_corpus.py](../../src/features/mine_full_corpus.py) (`tests/test_mine_full_corpus.py`: `8/8` passing; full suite: `26/26` passing).
- **Stage 1 (CPU, `12` workers, resumable every `50` clips)**: On-the-fly **Sparse PyrLK** + RANSAC Homography & Fundamental matrix (`10` pairs/clip, `pair_step=2` @ ~`15 FPS`, sequential `cap.read()` advance to avoid double HEVC seeks).
- **Stage 2 (GPU, RTX 3090)**: Top `20` active on-road clips per slice (`avg_movement >= 2.5`, `avg_traffic >= 2.0`, excluding parked/walk-out clips) refined with on-the-fly **`RAFT-Small`** (`8` iters, `12` pairs around each clip's peak frame).
- **Runtime**: **`35m 09s` total** (`31m 38s` Stage 1 + `3m 31s` Stage 2), `0` errors, `0 GB` extra video cache.
- **Outputs (gitignored)**: `runs/full_mining/pyrlk_telemetry.csv`, `runs/full_mining/raft_refined_candidates.{json,csv}`.

## Stage 1 Results: 70-Hour Corpus Telemetry (`4,268 / 4,270` OK, `2` too short)
- **Splits (zero date overlap)**: `train=2,998`, `val=634`, `test=636`
- **Recording-hour lighting**: `day=3,027 (70.9%)`, `night=671 (15.7%)`, `twilight=570 (13.4%)`
- **Motion & consensus**:
  - `pan_p90`: mean `7.56 px`, p90 `15.43 px`
  - `tilt_p90`: mean `16.93 px`, p90 `32.01 px` (**`2.2×` larger than horizontal pan**)
  - `roll_p90`: mean `1.12°`, p90 `1.90°`
  - `H_inl`: `0.715` | `F_inl`: `0.849` | `epi_err`: **`0.356 px`**
- **Disturbance shares**: `steady=64.0%`, `severe_shake_or_bump=33.2%`, `head_turn=1.6%`, `high_parallax=0.7%`, `unreliable_fit=0.4%`

| Lighting | `n` | `H_inl` | `F_inl` | `pan_p90` | `tilt_p90` | `head_turn` | `shake_bump` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `day` | 3,027 | 0.702 | 0.842 | 7.73 px | 16.89 px | 1.7% | 32.9% |
| `twilight` | 570 | 0.752 | 0.866 | 5.67 px | 15.95 px | 1.2% | 32.1% |
| `night` | 671 | 0.744 | 0.868 | 8.38 px | 17.93 px | 1.7% | 35.5% |

## Stage 2 Results: `RAFT-Small` Refined Top `100` Active On-Road Clips
| Stress Slice | `n` | Splits (`tr/va/te`) | Avg Warp MAE | Avg `H_inl` | Avg `F_inl` | Top Clip Highlight |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `steady_day` | 20 | `16 / 0 / 4` | 11.19 | 0.694 | 0.864 | `13-Nov-2024` (`traf=11.9`) |
| `head_turn_day_or_any` | 20 | `12 / 3 / 5` | 10.74 | 0.734 | 0.873 | `12-Nov-2024` (`traf=6.8`, `panM=18.5`) |
| `shake_or_bump` | 20 | `13 / 4 / 3` | 9.88 | 0.415 | 0.672 | `10-Dec-2024` (`traf=8.3`, `tiltM=59.0`) |
| `night_glare_traffic` | 20 | `13 / 1 / 6` | **6.05** | 0.696 | 0.871 | `28-Sep-2024` **test** (`traf=6.2`, `MAE=3.92`, `panM=21.2`) |
| `dense_mixed_traffic` | 20 | `12 / 6 / 2` | 11.18 | 0.456 | 0.699 | `20-Sep-2024` (`traf=12.2`, `tiltM=29.2`) |

## Key Learnings & Caveats
1. **Pitch/tilt threshold calibration caveat**: `severe_shake_or_bump` fired on **`33.2%`** of all riding frames because the helmet camera is angled slightly downward — at forward riding speed, vertical radial expansion at image center pushes raw `tilt_px` above the fixed `10 px` threshold even without a pothole. **Next fix**: classify bumps/shake using the **temporal derivative (jerk)** `|tilt_t - tilt_{t-1}|` (or per-clip high-pass filter) instead of absolute `tilt_px`!
2. **Disk-free scaling validated**: Mining all `70 hours` took **`35 min`** and **`0 GB`** of video cache (vs. `~4.4 TB` for full `15 FPS` Farneback caching).
3. **Outlier guard needed for `max_*` stats**: A few degenerate homography frames produced extreme `max_pan`/`max_roll` (`1464.5 px`, `176.4°`) — percentile (`p90`) stats remain completely robust; clamp or filter by `h_inl >= 0.35` when reporting raw camera angles.
4. **Night-glare test set ready**: `20` active night-traffic clips mined (`6` in the held-out `test` split with zero date leakage), including `28-Sep-2024` (`traf=6.2`, `MAE=3.92`).
