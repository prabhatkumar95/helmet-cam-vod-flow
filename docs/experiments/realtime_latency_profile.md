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
| **Teacher + `world` stride-3 + `160×90` HM** *(recommended)* | **`18.55`** | **`53.9 FPS`** | **`1.73×`** |
| Teacher + `world` stride-5 + `160×90` HM | `17.52` | `57.1 FPS` | `1.83×` |
| **Lightweight `yolov8n` + `PyrLK` + `160×90` HM** | **`11.25`** | **`88.9 FPS`** | **`2.85×`** |

> *Note:* These timings measure the **tracking + ego-compensation + trajectory heatmap** path. In the offline pilot, `GazeAhead` ran at ~`160 ms/keyframe` (`~2.5 s` for 16 keyframes per 4 s clip) — running `GazeAhead` every `6` frames (as already designed via keyframe interpolation) amortizes it to `~27 ms/frame` without changing visual smoothness.
