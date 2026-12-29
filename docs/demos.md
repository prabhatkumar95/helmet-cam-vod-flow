# Demos Gallery

All demos below are rendered strictly on **held-out `test` clips** (zero ride-date overlap with `train`/`val`). Full privacy-blurred H.264 showcase videos are hosted on the **[`v1.0-demos` GitHub Release](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/tag/v1.0-demos)** (faces & number plates blurred, zero repo bloat):

- **[Full 2-min 2×2 Showcase Reel (`5.5 MB`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/download/v1.0-demos/full_showcase_2x2_blurred.mp4)**
- [Clip 1: `steady_day` (`30 s`, `2.6 MB`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/download/v1.0-demos/showcase_01_steady_day_blurred.mp4)
- [Clip 2: `head_turn` (`30 s`, `3.0 MB`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/download/v1.0-demos/showcase_02_head_turn_blurred.mp4)
- [Clip 3: `night_glare_traffic` (`30 s`, `1.9 MB`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/download/v1.0-demos/showcase_03_night_glare_traffic_blurred.mp4)
- [Clip 4: `dense_mixed_traffic` (`30 s`, `2.8 MB`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/download/v1.0-demos/showcase_04_dense_mixed_traffic_blurred.mp4)

---

## 1. Approximate 360° Rider Surround HUD + Rider Focus Bubble + 3-Tier Warnings
![Approximate 360° Rider Surround HUD: Full vs Rider Focus Bubble](assets/surround_360_demo.gif)

- **Left:** Helmet-cam RGB with processing-level merged `rider + two-wheeler` units (`magenta = auto_rickshaw`).
- **Middle:** Full 360° view (`28 m`, all live actors + decaying head-yaw-rotated memory ghosts).
- **Right:** **Rider Focus Bubble** (`≤ 15 m`, top-6 dynamic/nearest live + top-5 freshest ghosts — **`−55.6%` to `−77.8%` clutter**).
- **Warnings:** Tier 0 silent `47.7%`, Tier 1 amber heads-up `48.6%`, **Tier 2 red alert `3.8%`**.

```bash
python src/visualization/run_surround_360_demo.py \
  --compare-focus --n-clips 4 --clip-seconds 15 --depth-stride 2 --world-stride 3
```
Details: [surround_360_warnings.md](experiments/surround_360_warnings.md).

---

## 2. Rider Surround BEV HUD: Fast Flat-Ground vs. Depth Anything V2
![Rider Surround BEV HUD comparison](assets/tesla_bev_compare.gif)

- Compares **zero-overhead flat-ground BEV** (`53.9 FPS` teacher mode) against **`Depth Anything V2 Small` BEV** (pseudo-metric depth) with yellow-striped **`auto_rickshaw`** icons and merged rider/pillion units (**`−86.7%`** duplicate `person` tracks).

```bash
python src/visualization/run_tesla_bev_demo.py \
  --compare-depth --merge-riders --n-clips 4 --clip-seconds 15 --depth-stride 2 --world-stride 3
```
Details: [tesla_bev_surround_hud.md](experiments/tesla_bev_surround_hud.md).

---

## 3. Ego-Compensated Traffic Dynamics & Focus-Direction Heatmap
![Ego-compensated Indian traffic-dynamics demo](assets/traffic_dynamics_demo.gif)

- **Left:** Fused `YOLO11x + YOLOWorld-X` + `ByteTrack` with `PyrLK` homography-warped `1.5 s` trails & top-6 salient labels.
- **Right:** EMA-smoothed trajectory focus-direction heatmap (`adj_CC = 0.9704`, CoM jitter `−60.2%` vs raw).

```bash
python src/visualization/run_traffic_tracker_demo.py \
  --clip-seconds 10 --fuse-indian-classes --ego-comp-tracks --merge-riders \
  --world-stride 3 --heatmap-size 160x90
```
Details: [traffic_dynamics_prototype.md](experiments/traffic_dynamics_prototype.md).
