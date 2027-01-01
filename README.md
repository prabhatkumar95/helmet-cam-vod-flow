# Helmet Cam VOD Flow 🪖📹

[![CI](https://github.com/prabhatkumar95/helmet-cam-vod-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-213%20passing-brightgreen)

**Ego-compensated perception, Indian mixed-traffic tracking, and approximate 360° rider surround awareness from a single multi-axis helmet camera** (`70 h` / `4,270` clips / `75` ride dates).

![Approximate 360° Rider Surround HUD: Full vs Rider Focus Bubble](docs/assets/surround_360_demo.gif)

*`RGB` · `Full 360°` · **`Rider Focus Bubble`** (`≤15 m`, top-6 dynamic/nearest + top-5 ghosts, **−56% to −78% clutter**). Active red alerts fire on only **`3.8%`** of frames.*

---

## Highlights
| Metric | Result |
|---|---|
| **Data & Splits** | `4,270` valid clips · `75` ride dates · **`0` date leakage** |
| **Indian-Class Tracking** | `YOLO11x + YOLOWorld-X` fused before `ByteTrack` · **`665` `auto_rickshaw` obs** |
| **Rider + Bike Merging** | Duplicate `person` tracks **`2,782 → 371` (`−86.7%`)** before tracking |
| **Ego Compensation** | Bump FA **`−84%`** · false `crossing_in` **`−37%` to `−74%`** · jitter **`−60%`** |
| **Real-Time Speed** | **`53.9 FPS`** teacher (`world` stride-3) · **`88.9 FPS`** lightweight (`yolov8n`) |
| **Automated Tests** | **`213 / 213` passing** |

## Explore
- **[docs/README.md](docs/README.md)** — Architecture diagram, full benchmark table, honest negative results & experiment index
- **[docs/demos.md](docs/demos.md)** — Gallery of all 3 GIF demos + **[2-min privacy-blurred showcase videos (`v1.0-demos`)](https://github.com/prabhatkumar95/helmet-cam-vod-flow/releases/tag/v1.0-demos)**
- **[src/README.md](src/README.md)** — Codebase module map (`features/`, `evaluation/`, `visualization/`, etc.)
- **[data/README.md](data/README.md)** — Dataset stats, leak-free grouped splits & privacy rules

## Quick Start
Works out of the box on CPU — no private `runs/full_mining/` files required:

```bash
pip install -e .
python -m unittest discover -s tests
python -m src.cli --synthetic-smoke --out runs/smoke.mp4
python -m src.cli --video your_clip.mp4 --preset fast
```

GPU demo pipelines (fused-tracker BEV, 360° warnings) live in `src/visualization/` — start with [src/README.md](src/README.md).

## License
MIT — see [LICENSE](LICENSE).