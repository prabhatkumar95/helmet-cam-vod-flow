# Tesla-Style Rider Surround BEV HUD: Fast Flat-Ground vs. Depth Anything V2 (2026-12-29)

## Objective
Provide an intuitive, dark-mode **Tesla-style Bird's-Eye View (BEV) surround display** tailored to Indian mixed traffic from a **single helmet-mounted camera**, offered in **two honest modes**:
1. **Fast Flat-Ground BEV (`approx. monocular BEV`)** — inverse-perspective projection from each tracked bounding box's ground-contact bottom center `(cx, y2)` with zero extra model overhead (`53.9 FPS` teacher / `88.9 FPS` lightweight mode).
2. **Depth-Enhanced BEV (`Depth Anything V2 Small`)** — runs `depth-anything/Depth-Anything-V2-Small-hf` (FP16, stride `2`) and samples the robust lower-center median pseudo-metric depth inside each tracked box to place occluded/off-frame actors more faithfully.

> **Honesty note:** Single-camera depth and flat-ground projection are both **approximate forward-cone estimates** (not LiDAR-grade metric 360° 3D). Every panel explicitly labels its assumption in the footer badge.

---

## Implementation
- **`src/visualization/bev_renderer.py`** — pure NumPy/OpenCV dark-mode HUD:
  - Stylized Indian-road top-down silhouettes (`car`, `truck`/`bus`, yellow-striped **`auto_rickshaw`**, `motorcycle`/`bicycle`, `handcart`, `person`/`dog`/`cow`).
  - Motion-intent halos & capped arrows (`approaching` = coral red, `crossing_in` = amber, `receding` = blue, `parallel` = sage, `stationary` = gray).
  - Ego motorcycle at bottom-center with glowing directional arc & leaning path ribbon steered by the locked **`160×90` EMA focus-direction heatmap**.
  - Top status pills (`EGO`, `TRAFFIC`, `ACTORS`) with arrow/trail clipping strictly below the pill bar.
- **`src/features/monocular_depth.py`** — lazy `DepthAnythingEstimator` wrapper + pure-NumPy `sample_box_depth_m` and `relative_inv_depth_to_meters`.
- **`src/visualization/run_tesla_bev_demo.py`** — supports `--compare-depth` (3-pane `RGB | Fast BEV | Depth BEV`), `--use-depth`, `--n-clips`, `--clip-seconds`, `--depth-stride`, and `--world-stride`.

### Key Geometry Calibration Fix
- Initial `horizon_frac = 0.36` clamped mid-distance actors against the top edge. Updating to `horizon_frac = 0.12`, `focal_k = 5.2`, `half_fov_tan = 0.48` (matching our pavement-seam VP proxy) spread actors cleanly across `5m–25m`.

---

## Verified `60 s` Multi-Clip Run (`4 × 15 s`, `900` steps)
Command:
```bash
python src/visualization/run_tesla_bev_demo.py \
  --compare-depth --n-clips 4 --clip-seconds 15 \
  --depth-stride 2 --world-stride 3 --out-dir runs/tesla_bev_compare_60s
```
- **Total wall time:** **`51.72s`** (including initial `99.2 MB` HF download, HD decode, `YOLO11x + YOLOWorld-X + Depth Anything V2 + PyrLK + ByteTrack`, dual BEV rendering, and MP4 encode).
- **Classes tracked across `4` held-out `test` clips (`660` total `auto_rickshaw` obs):**

| Slice | `auto_rickshaw` obs | Key Ego Regimes | Key Traffic Regimes |
|---|---:|---|---|
| `steady_day` | `160` | `stopped=107`, `steady_cruise=70`, `turning_or_weaving=27`, `sustained_head_check=21` | `stopped_congestion=107`, `active_mixed_traffic=106`, `light_flowing=12` |
| `head_turn_day_or_any` | `319` | `steady_cruise=105`, `sustained_head_check=61`, `turning_or_weaving=57`, `bump_or_shock=2` | `active_mixed_traffic=145`, `dense_crawl=60`, `light_flowing=20` |
| `night_glare_traffic` | `47` | `steady_cruise=200`, `turning_or_weaving=14`, `sustained_head_check=11` | `dense_crawl=131`, `active_mixed_traffic=78`, `light_flowing=16` |
| `dense_mixed_traffic` | `134` | `steady_cruise=113`, `turning_or_weaving=47`, `sustained_head_check=34`, `stopped=31` | `active_mixed_traffic=146`, `dense_crawl=47`, `stopped_congestion=31`, `light_flowing=1` |

- **Qualitative takeaway (`preview_grid.png`):** On `night_glare_traffic`, `Depth Anything V2` cleanly separates the two close scooters ahead (`~8m`) and handles the partially cropped adjacent car on the right more naturally than flat-ground projection. Both modes stay visually readable with zero top-bar clutter.

---

## Committed Asset & Tests
- Portfolio GIF: [`docs/assets/tesla_bev_compare.gif`](../assets/tesla_bev_compare.gif) (3-pane comparison across all 4 held-out `test` clips).
- Unit tests (generated via local `strata/qwen4-35b-a3b-balanced`, verified independently):
  - `tests/test_bev_renderer.py`: `14` tests (`0.012s`)
  - `tests/test_monocular_depth.py`: `7` tests (`0.010s`)
  - Full suite: **`154 / 154` passing in `0.121s`**.
