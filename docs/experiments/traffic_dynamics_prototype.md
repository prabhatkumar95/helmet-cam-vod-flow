# Long-Term Traffic-Dynamics Prototype (2026-12-28)

## Objective
Address two gaps identified after the single-pair (`~67 ms`) focus-direction pilots:
1. **Long-term temporal context**: move beyond isolated frame pairs to rolling multi-second (`1–3 s`) rider/camera ego state and temporally smoothed focus-direction distributions.
2. **Traffic-movement understanding**: track persistent road actors (`YOLO11x + ByteTrack`) to distinguish `approaching`, `crossing_in`, `parallel`, `stationary`, and `receding` traffic, and summarize coarse scene-level traffic regimes (`stopped_congestion`, `dense_crawl`, `active_mixed_traffic`, `light_flowing`).

## Implementation
- **`src/features/traffic_dynamics.py`**:
  - `RollingEgoState` (`window_size=15`): classifies `stopped`, `bump_or_shock` (`tilt_jerk >= 12.0` or `|roll| >= 3.0`), `sustained_head_check` (`>=4/6` recent frames with consistent large horizontal pan), `turning_or_weaving`, and `steady_cruise`.
  - `TrackBuffer` (`max_age_s=2.5`) + `classify_track_trend`: estimates smoothed `(vx, vy)` and log-area growth over a `~1.2 s` lookback window, assigns motion tags, and projects positions `0.7 s` forward.
  - `build_trajectory_attention_map`: smooth full-frame focus-direction distribution centered on *projected* actor positions weighted by trend salience (with weak center fallback).
  - `EMAAttentionSmoother` (`alpha=0.35`): temporal exponential moving average smoothing across frames.
  - `classify_traffic_regime`: scene-level state from actor counts, dynamic actor counts, and rolling ego behavior.
- **`src/visualization/run_traffic_tracker_demo.py`**: runs `YOLO11x + ByteTrack` + rolling `PyrLK` ego state + EMA focus-direction heatmap across `3 × 10 s` held-out `test` clips (`15 FPS`, `450` steps total).
- **`tests/test_traffic_dynamics.py`**: `29` unit tests (written via local `strata/qwen4-35b-a3b-balanced`, verified independently). Full suite: **`82/82` passing in `0.064s`**.

## Environment Note
- `ultralytics` auto-update tried installing `lap>=0.5.12` into system base Python (`cp313`) instead of conda `helmet_cam_data` (`cp310`). Installed `lap-0.5.14` explicitly into `helmet_cam_data`.
- Demo ran in `22s` on RTX 3090 after acquiring exclusive GPU reservation via `workstation-broker` (`release_gpu_reservation` called immediately after).

## Verified Results (`runs/traffic_tracker_demo/metrics.json`, gitignored)

### Temporal Stability (450 frames across 3 held-out test clips)
| Metric | Raw (unsmoothed) | EMA (`alpha=0.35`) | Change |
|---|---:|---:|---:|
| Mean adjacent-frame `CC` | `0.8509` | **`0.9680`** | **`+0.1171`** |
| Mean CoM jitter (px, `640×360`) | `30.05` | **`12.64`** | **`−57.9%`** |

### Per-Clip Breakdown (`3 × 10 s`, `150` steps/clip)
| Slice | Unique IDs | Ego Regimes | Traffic Regimes | Motion Tags (frame-actor obs) |
|---|---:|---|---|---|
| `head_turn_day_or_any` (`23-Jan-2025`) | `120` | `turning_or_weaving=53`, `steady_cruise=48`, `sustained_head_check=47`, `bump_or_shock=2` | `active_mixed_traffic=95`, `dense_crawl=28`, `light_flowing=27` | `parallel=404`, `approaching=307`, `stationary=198`, `crossing_in=187`, `receding=180` |
| `night_glare_traffic` (`28-Sep-2024`) | `97` | `steady_cruise=124`, `turning_or_weaving=16`, `sustained_head_check=10` | `active_mixed_traffic=96`, `dense_crawl=44`, `light_flowing=10` | `stationary=455`, `receding=296`, `crossing_in=294`, `parallel=204`, `approaching=185` |
| `dense_mixed_traffic` (`24-Jan-2025`) | `184` | `steady_cruise=72`, `turning_or_weaving=37`, `sustained_head_check=31`, `stopped=10` | `active_mixed_traffic=109`, `dense_crawl=27`, `stopped_congestion=10`, `light_flowing=4` | `approaching=583`, `stationary=495`, `parallel=462`, `receding=338`, `crossing_in=284` |

Outputs (gitignored): `runs/traffic_tracker_demo/{traffic_understanding_demo.mp4,preview_grid.png,metrics.json}`.

## Qualitative Audit Findings (`preview_grid.png`)
What worked well:
- Smooth right-pane focus heatmaps highlight genuinely relevant traffic regions (junction gap in `head_turn`, close scooter + oncoming headlamps in `night_glare_traffic`, cross-traffic motorcycles + nearby riders in `dense_mixed_traffic`) while ignoring the parked car in `night_glare_traffic`.
- Rolling ego state cleanly distinguishes sustained head checks (`47`, `31`, `10` frames) and stopped traffic (`10` frames) from momentary bumps (`2` frames).

Issues to fix next:
1. **Uncompensated ego motion on track trails**: raw image `(cx, cy)` trajectories sweep sideways during head turns and subtle helmet shifts, inflating `crossing_in` / `approaching` tags (e.g., stopped riders at a red light in `dense_mixed_traffic`). Fix by compensating track history with cumulative `PyrLK` homography/pan-tilt before classifying trend, and shorten trails to `1.0–1.5 s`.
2. **Missing Indian-road classes in COCO `yolo11x`**: auto-rickshaws are mislabeled as `truck` in `head_turn`. Follow up by fusing `yolov8x-worldv2` Indian classes (`auto_rickshaw`, `handcart`, `dog`).
3. **Dense label clutter in left pane**: render `#id cls:tag` text only for top-K salient (`approaching`/`crossing_in`) actors to keep demos readable.

## Fused Indian-Class Tracker (`yolo11x + yolov8x-worldv2 → ByteTrack`, 2026-12-28)
Added **`src/features/fused_tracker.py`** (unifying closed-set `yolo11x` with open-vocab `yolov8x-worldv2` Indian-road classes via `fuse_frame_detections` before `BYTETracker.update`) and **`--fuse-indian-classes`** in `src/visualization/run_traffic_tracker_demo.py`. Added **`tests/test_fused_tracker.py`** (`13` pure-numpy tests via local `strata/qwen4-35b-a3b-balanced`; full suite now **`95/95` passing in `0.066s`**).

Ran in **`27s`** (`+5s` vs. `yolo11x`-only `22s`) into `runs/traffic_tracker_demo_fused/` (gitignored):

| Metric | `yolo11x` only | Fused `yolo11x + yoloworld_x` | Change |
|---|---:|---:|---:|
| Total unique track IDs (3 clips) | `401` | **`352`** | **`−12.2%` fragmentation** |
| `auto_rickshaw` tracked obs | `0` | **`329`** (`219` / `12` / `98`) | **New Indian class** |
| Raw mean adj-frame `CC` | `0.8509` | `0.8571` | `+0.0062` |
| EMA mean adj-frame `CC` | `0.9680` | **`0.9690`** | `+0.0010` |
| EMA mean CoM jitter (px) | `12.64` | `12.89` | `+0.25 px` (`−57.5%` vs raw `30.31`) |

Visually confirmed in `runs/traffic_tracker_demo_fused/preview_grid.png`: magenta trails lock onto both green-and-yellow auto-rickshaws in `head_turn_day_or_any`, while `night_glare_traffic` tags passing cars `receding`/`parallel` and keeps the EMA focus heatmap centered on the motorcyclists and lane ahead.

## Next Steps
- Ego-compensate `TrackBuffer` trajectories using `PyrLK` homography/rotation, shorten trails to `1.0–1.5 s`, and label only top-K salient (`approaching`/`crossing_in`) actors.
- Fuse `EMA` trajectory heatmap with `GazeAhead` + ego-compensated `RAFT-Small` residual on expanded span-level CVAT reviews.
