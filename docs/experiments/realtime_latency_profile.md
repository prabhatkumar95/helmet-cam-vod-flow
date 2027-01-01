# Real-Time Latency Profile & Optimization (2026-12-29)

## Objective
Profile the locked **`GazeAhead + ego-compensated fused tracks`** perception path per stage on dense mixed traffic (`runs/blind_focus_review/blind-06.mp4`, `90` frames after `15` warmup, RTX 3090 CUDA FP16) and identify high-ROI optimizations toward real-time (`30+ FPS`) operation.

Script: `src/evaluation/profile_pipeline_latency.py` (output gitignored: `runs/latency_profile/profile.json`).

---

## Per-Stage Latency Breakdown (`640×360`, dense mixed traffic)

| Stage | Device | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| **`traj_heatmap_640x360`** *(bottleneck!)* | CPU | **`8.99`** | `8.57` | `11.96` |
| `yolo11x_fp16` | GPU FP16 | `7.82` | `7.76` | `8.10` |
| `yoloworld_x_fp16` | GPU FP16 | `7.71` | `7.66` | `8.09` |
| `pyrlk_homography` (`return_H=True`) | CPU | `5.24` | `5.23` | `5.52` |
| `yolov8n_fp16` *(lightweight mode)* | GPU FP16 | `3.09` | `3.08` | `3.28` |
| `fuse_and_bytetrack` | CPU | `1.48` | `1.47` | `1.66` |
| `ego_comp_and_trend` | CPU | `0.83` | `0.84` | `0.96` |
| **`traj_heatmap_160x90` + upsample** | CPU | **`0.61`** | `0.61` | `0.77` |

**Key profiling surprise:** Building the smooth Gaussian trajectory heatmap on a full `640×360` grid (`8.99 ms`) was the **single slowest stage** — slower than both `yolo11x` (`7.82 ms`) and `yolov8x-worldv2` (`7.71 ms`). Computing it at `1/4` resolution (`160×90`) and bilinearly upsampling yields a **`14.7×` speedup (`8.99 → 0.61 ms`)** with zero meaningful change to a smooth focus-direction distribution.

---

## End-to-End Mode Comparison (Projected on RTX 3090)

| Mode | Mean Latency (ms) | Throughput (FPS) | Speedup vs. Full-Res |
|---|---:|---:|---:|
| Teacher full-res every frame (`yolo11x + yoloworld_x + PyrLK + 640×360 HM`) | `32.07` | `31.2 FPS` | `1.00×` |
| **Traj-Only Real-Time Mode** — Teacher + `world` stride-3 + `160×90` HM *(recommended, no `GazeAhead`)* | **`18.55`** | **`53.9 FPS`** | **`1.73×`** |
| Teacher + `world` stride-5 + `160×90` HM | `17.52` | `57.1 FPS` | `1.83×` |
| **Traj-Only Real-Time Mode + Amortized `GazeAhead` Keyframes** (research branch, stride 6, +`26.7 ms` est.) | **`~45.2`** | **`~22.1 FPS`** | `0.71×` |
| **Lightweight `yolov8n` + `PyrLK` + `160×90` HM** | **`11.25`** | **`88.9 FPS`** | **`2.85×`** |

> *Note (two paths, honestly separated):* The **Traj-Only Real-Time Mode** (`18.55 ms` / `53.9 FPS`) is the production path — it does **not** run `GazeAhead`. The **research branch** row adds the documented amortized `GazeAhead` keyframe cost (`~160 ms`/keyframe run every `6` frames → `+26.7 ms/frame` est., `18.55 + 26.7 ≈ 45.2 ms` → `~22.1 FPS`), which keeps the offline 6-clip ablation's `adj_CC = 0.9941` attention prior but at roughly a quarter of the throughput. In the offline pilot, `GazeAhead` ran at ~`160 ms/keyframe` (`~2.5 s` for 16 keyframes per 4 s clip) — running it every `6` frames (as already designed via keyframe interpolation) amortizes it to `~27 ms/frame` without changing visual smoothness.

---

## Verified End-to-End Demo Run (`--world-stride 3 --heatmap-size 160x90`)
Applied both optimizations to `src/visualization/run_traffic_tracker_demo.py` (with exact coordinate scaling of `proj_x`/`proj_y` to `(hm_w, hm_h)`) and re-ran the full `3 × 10 s` (`450`-step) held-out `test` demo into `runs/traffic_tracker_demo_fast/`:

| Metric | Full-Res (`stride=1`, `640×360` HM) | Optimized (`stride=3`, `160×90` HM) | Delta |
|---|---:|---:|---:|
| Wall time (incl. model load, decode, render, MP4 encode) | `28s` | **`21.41s`** | **`−23.6%`** |
| `auto_rickshaw` tracked obs (`3` clips) | `329` (`219`/`12`/`98`) | **`343`** (`226`/`14`/`103`) | **`+4.3%`** |
| EMA mean adj-frame `CC` | `0.9703` | **`0.9704`** | `+0.0001` |
| EMA mean CoM jitter (px, `640×360` scale) | `12.17` | `12.45` | `+0.28 px` |
| Unique track IDs | `352` | `369` | `+4.8%` |

Verified **`133/133` unit tests** remain intact with zero behavioral regressions.
