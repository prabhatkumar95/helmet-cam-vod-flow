# Focus-Direction Fusion Ablation & Blind Check (2026-12-29)

## Objective
Test whether adding **reliability-gated out-of-box `RAFT-Small` residual motion** on top of **`GazeAhead + ego-compensated fused tracks`** improves the general focus-direction heatmap enough to justify its extra compute and noise.

All variants share:
- Identical frame sequences
- Independent `EMAAttentionSmoother(alpha=0.35)` state per variant
- Fused `YOLO11x + yolov8x-worldv2 → ByteTrack` with `PyrLK` homography-warped `TrackBuffer` trails (`1.5 s`)
- No future leakage (`GazeAhead` uses backward-looking `0.5 s` forecast windows ending at `frame - 15`; `RAFT-Small` uses `current → previous` flow indexed on the current frame)

---

## 1. Four-Way Validation Pilot (`span-01..03`, `270` scored frames)
Script: `src/evaluation/compare_focus_direction_variants.py` (outputs gitignored in `runs/focus_direction_variants/`).

| Variant | Mean adj-frame `CC` | Mean CoM jitter (px) | Median anchor CoM err (% diag, descriptive `n=3`) |
|---|---:|---:|---:|
| `center` | `1.0000` | `0.00` | `18.98%` |
| `gazeahead` | `0.9953` | `5.71` | `21.26%` |
| **`gazeahead_traj`** | **`0.9909`** | **`8.86`** | **`18.84%`** |
| `gazeahead_traj_raft` | `0.9856` | `11.41` | `20.78%` |

- Traffic tracks shifted the top `3×3` direction bin on **`41 / 270` frames (`15.2%`)** vs. `GazeAhead` alone (`span-01=0`, `span-02=5`, `span-03=36`).
- Gated `RAFT-Small` shifted the top `3×3` bin on **`19 / 270` frames (`7.0%`)** vs. `gazeahead_traj`, all in dense traffic (`span-03`), while raising mean CoM jitter from **`8.86 → 11.41 px` (`+28.8%`)**.

---

## 2. Six-Clip Held-Out `test` Blind A/B Check (`blind-01..06`, `540` scored frames)
Script: `src/evaluation/build_blind_focus_review.py` (outputs gitignored in `runs/blind_focus_review/`).

Randomized side-by-side `Option A | Option B` videos (identical warm `COLORMAP_INFERNO` overlays, `0.55` max alpha, secret key in `blind_key.json`) across all 5 stress slices (`steady_day`, `head_turn_day_or_any`, `shake_or_bump`, `2 × night_glare_traffic`, `dense_mixed_traffic`).

**Human visual finding:** Option A and Option B were **nearly indistinguishable** to the naked eye across the 3-second clips.

**Unblinded quantitative metrics (`metrics_hidden.json`):**

| Clip | Slice | `dom_bin_diff` (/90) | `gazeahead_traj` `adj_CC` / jitter | `+ gated RAFT` `adj_CC` / jitter | Steadier |
|---|---|---:|---:|---:|---|
| `blind-01` | `steady_day` | `0` | **`0.9961`** / **`6.99 px`** | `0.9948` / `8.64 px` | `gazeahead_traj` |
| `blind-02` | `head_turn_day_or_any` | `16` | **`0.9944`** / **`10.62 px`** | `0.9907` / `12.43 px` | `gazeahead_traj` |
| `blind-03` | `shake_or_bump` | `0` | **`0.9958`** / **`6.12 px`** | `0.9924` / `8.16 px` | `gazeahead_traj` |
| `blind-04` | `night_glare_traffic` | `4` | **`0.9963`** / **`7.33 px`** | `0.9923` / `9.72 px` | `gazeahead_traj` |
| `blind-05` | `night_glare_traffic` | `12` | **`0.9884`** / `12.13 px` | `0.9865` / **`10.89 px`** | split |
| `blind-06` | `dense_mixed_traffic` | `7` | **`0.9934`** / **`7.91 px`** | `0.9902` / `8.25 px` | `gazeahead_traj` |
| **Mean** | **All 6 test clips** | **`6.5 / 90` (`7.2%`)** | **`0.9941` / `8.52 px`** | `0.9912` / `9.68 px` (**`+13.6%` jitter**) | **`gazeahead_traj`** |

---

## Decision (Honest Negative Result for Default `RAFT` Fusion)
- **Locked working baseline:** **`gazeahead_traj`** (`GazeAhead` + ego-compensated fused `YOLO11x + yolov8x-worldv2 → ByteTrack` trajectories + `EMA alpha=0.35`).
- **Dropped from default focus-direction path:** reliability-gated out-of-box `RAFT-Small` residual. Across `540` held-out `test` frames it agreed with `gazeahead_traj` on the top `3×3` direction **`92.8%`** of the time, looked visually indistinguishable side-by-side, added GPU inference cost, lowered `adj_CC` on **`6/6`** clips, and increased CoM jitter on **`5/6`** clips (**`+13.6%`** mean). Keep `RAFT-Small` strictly as an optional module for untracked-obstacle experiments.
- **Visualization lesson:** Future A/B comparisons between similar heatmaps should include a **diverging difference pane** (`blue = removed`, `red = added`, plus a CoM shift arrow) rather than two identical warm overlays alone.

## Verification
- Unit tests: `tests/test_focus_direction_variants.py` (`31` tests). Full suite: **`133 / 133` passing**.
