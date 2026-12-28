# Experiment Log: Rider-Attention CVAT Pilots, GazeAhead & Road-Reference Calibration
**Date**: 2026-12-28

## Hypothesis / Goal
Because "hazard" on Indian roads is subjective, explore reframing annotation around **what the rider appears to be checking / monitoring** in a helmet-mounted camera view — using **CVAT** locally for human review, testing a road-trained attention model (`GazeAhead`, BDD-A checkpoint) for **human-in-the-loop verification**, moving from single-frame points to **temporal heatmap spans**, and evaluating a **pavement-seam road-forward reference** to account for helmet-mount offset.

## 1. Blind CVAT Rider-Attention Pilot (`5` validation clips)
- **Setup**: 5 validation windows (4 s each, no model overlays), 1 review frame per clip (`runs/cvat_rider_attention/`, gitignored).
- **Results (`pilot_results.json` & `ranked_pilot_results.json`)**:
  - **5 / 5 jobs completed**: `4` clips with candidate points (`14` total points), `1` clip tagged `Unclear` (`attention-02`, frame `60`).
  - **Multi-point finding**: Reviewers naturally placed `2–5` distinct points per clip; ranking pass established **`4` primary** and **`10` secondary** points.
  - **Frame-center baseline vs. any click**: Center sector (`M2`) hit **`3 / 4`** clips; median nearest-point error **`8.3%`** of image diagonal.
  - **Frame-center baseline vs. primary click**: Center sector matched only **`2 / 4`** clips; median primary error **`20.4%`** of image diagonal (mean `20.6%`).
  - **Grid coverage gap**: Existing `5×2` hazard grid covered only **`7 / 14`** total points and **`2 / 4`** primary points (misses: mirror/instruments in `attention-03`, top-of-frame target in `attention-05`) → **keep full-image coordinates for attention**.

## 2. Model-Assisted Verification (`GazeAhead`, BDD-A Checkpoint)
- **Note**: Original BDD-A checkpoint link returned `404`; used the BDD-A-trained [GazeAhead](https://github.com/dionkrith/GazeAhead) RGB-only checkpoint (`0.5 s` forecast horizon, `sha256: 98d931d6...f442`, CUDA).
- **Blind check vs. the `4` primary pilot points (`runs/cvat_attention_assisted/model_predictions.json`)**:
  - Closer than frame center on **`3 / 4`** clips.
  - Median error: **`15.9%`** of image diagonal vs. **`20.4%`** for frame center.
  - Per-clip errors (`model / center`): `attention-01` `8.0% / 11.8%`, `attention-03` **`33.8% / 32.2%`** (mirror/instruments miss), `attention-04` **`3.7% / 9.5%`**, `attention-05` `23.8% / 28.9%`.
- **Fresh assisted review batch (`5` new validation clips, `review_results.json`)**:
  - **`1` accepted** as proposed (`verify-04`, `night_glare_traffic`, `0 px`).
  - **`3` moved** (`verify-01`: `174.5 px` / `15.8%` diag; `verify-03`: `101.1 px` / `9.2%` diag; `verify-05`: `229.6 px` / `20.8%` diag).
  - **`1` marked `corrected` without moving** (`verify-02`, `head_turn`, `0 px` — kept distinct from `accepted`).
  - Median moved distance: **`15.8%`** of image diagonal.
  - *Caveat*: With `n=5`, this confirms the editing workflow works, not yet whether assisted editing is faster than clicking from scratch.

## 3. Temporal Attention Heatmap Overlays (`runs/cvat_attention_temporal/`)
- Switched from a single fixed-frame point to **16 temporally interpolated `GazeAhead` heatmaps per clip** rendered over continuous video (`rider_attention_overlay.mp4`, `12 s` across `3` clips; `overlay_preview.png`).
- **CVAT workflow**: Span-level verdict (`direction matches`, `direction mismatch`, `unclear`) rather than forcing a single fixation pixel.
- **Status**: Overlays are marked **uncalibrated** with respect to helmet-mount angle and eye-to-camera offset.

## 4. Pavement-Seam Road-Forward Reference & Reweighted Overlay Comparison
- **Why**: Helmet cameras sit above/offset from eye level and may be mounted at an angle; no hardware mount calibration exists for the historical recordings.
- **Extraction (`runs/cvat_attention_temporal/road_reference/pavement_reference.json`)**:
  - Source clip: `19-Oct-2024/H_VIDEO_19102024145704_1729330024050.mp4` (`2304×1296`, analyzed at `960×540`, `0:57`).
  - Optical-flow FOE was inconsistent, so used least-squares intersection of length-weighted LSD segments on two longitudinal pavement seams across `4` frames (`1698, 1710, 1722, 1734`).
  - Median vanishing-point proxy: **`(464.0, 33.7)` px** (`u=0.483, v=0.062` normalized; full-res `(1113.7, 80.8)`).
  - Horizontal stability: **`458.1–470.2 px` (`12.1 px` spread)**; vertical stability: **`7.5–62.3 px` (`54.9 px` spread)** due to pitch/road variation.
- **Side-by-side comparison (`compare_overlay.py`, `smoke ok`, `comparison.mp4` `120` frames @ `30 FPS`, `1920×540`)**:
  - Reweight formula: `adjusted = normalize_map(normalize_map(interpolate(maps)) * (1 + 0.65 * corridor_prior))` (prior gated off above VP, `~0` off-axis so off-axis evidence is preserved).
  - Evaluated over `37` observed frames (`clip 30..66`, `source 1698..1734`; fade frames excluded; `comparison_metrics.json`):
    - **Corridor saliency share (original)**: median **`95.40%`** (`0.9449–0.9614`)
    - **Corridor saliency share (road cue)**: median **`96.38%`** (`0.9563–0.9694`)
    - **Delta**: median **`+0.97 pp`** (`+0.80` to `+1.15 pp`)
    - **Peak displacement**: median **`16.1 px`** (`p90=29.5 px`, `max=30.9 px` on `960×540`, `~1.5%` diagonal).
  - **Visual check (`comparison_preview.png`, frame `48`)**: Both heatmaps are heavily concentrated behind the centered red scooter/rider (`mean=0.020`, `p95=0.084`, `p99=0.502`, `max=1.000`), so the road-forward cue produces only a subtle visual shift on a straight road where `GazeAhead` is already well-centered.

## Key Limitations & Next Steps
1. **No true helmet-to-eye calibration**: Pavement seams yield only a *local road-forward proxy* on one straight stretch — they do not recover camera height, eye-to-camera parallax (which matters for mirrors, instruments, and adjacent vehicles), or mount roll across different ride sessions. A short parked calibration clip looking at a distant eye-height landmark is needed for future rides.
2. **Car-to-helmet domain gap**: `GazeAhead` was trained on car-mounted `BDD-A`, so it misses rider-specific cues like mirrors/instruments (`attention-03`). Closer future adaptation target: **IIIT Hyderabad `MOTOR` dataset** (helmet video + real rider eye gaze in dense mixed traffic).
3. **Small sample sizes**: `n=4` blind primary points and `n=5` assisted clips validate workflow mechanics, not final model generalization or annotation speedup.
4. **Artifacts**: All CVAT media, JSON exports, heatmaps, and comparison videos remain local under `runs/` (gitignored per strict privacy rules).

---

## 5. 3-Way General Focus-Direction Comparison (`span-01..03`, `48` frames)
**Date**: 2026-12-28 | **Code**: [direction_metrics.py](../../src/evaluation/direction_metrics.py), [compare_direction_baselines.py](../../src/evaluation/compare_direction_baselines.py), [test_direction_metrics.py](../../tests/test_direction_metrics.py) (`53 / 53` unit tests passing in `0.104s`).

| Method | Median CoM Err (% diag) | `3×3` Top-1 / Top-2 | Adj. `CC` ↑ | CoM Jitter ↓ |
| :--- | ---: | :---: | ---: | ---: |
| **Center Gaussian** | **18.98%** | `0/3` / `1/3` | `1.000` | `0.0 px` |
| **`GazeAhead`** | 20.76% | `0/3` / `1/3` | **`0.766`** | **`43.1 px`** |
| **`GazeAhead + RAFT Motion`** (`w=0.35`) | 23.52% | `0/3` / `1/3` | `0.728` | `48.6 px` |

- **Per-clip anchor error (`frame 60`, `center / GazeAhead / GazeAhead+Motion`)**:
  - `span-01` (`steady_day`, upper-left bus/tree gap): `22.2% / 21.4% / 27.2%`
  - `span-02` (`head_turn`, crossing van): `17.3% / 7.9% /` **`7.6%`** (`top2=HIT` on all three)
  - `span-03` (`dense_mixed_traffic`, rear-view mirror): `19.0% / 20.8% / 23.5%`
- **Artifacts (gitignored)**: `runs/direction_comparison/metrics.json`, `runs/direction_comparison/direction_comparison_grid.png`.
- **Key learnings**:
  1. Motion cue helped on the **crossing-van case (`span-02`: `7.9% → 7.6%`)**, where independent motion reinforces the approaching object.
  2. Non-motion rider checks (**upper-left sightline gap** in `span-01`, **rear-view mirror** in `span-03`) are missed by both car-trained `GazeAhead` and optical flow.
  3. Unsmoothed single-pair motion slightly lowered temporal stability (`adj_CC: 0.766 → 0.728`, `jitter: 43.1 → 48.6 px`) — **add EMA temporal smoothing** before running a larger span-level ablation.
