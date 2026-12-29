# Dataset & Splits (`data/`)

Overview of the private helmet-cam corpus and leak-free splitting scripts. **No raw videos, CSV stats, caches, or split manifests are committed to Git.**

## Corpus Summary
- **Scale:** `4,270` valid clips (`13` corrupt all-zero clips dropped) · **`70.0 hours`** · **`75` unique ride dates** (`Sep 2024 – Jan 2025`, `2304×1296` @ `30 FPS`).
- **True-hour lighting distribution:**
  - `day (07–17)`: `3,029` (`70.9%`, median brightness `116.6`)
  - `night (19–05)`: `671` (`15.7%`, median brightness `67.9`)
  - `twilight (06, 18)`: `570` (`13.3%`, median brightness `96.8`)

## Leak-Free Ride-Date-Grouped Splits (`create_grouped_splits.py`)
Always use `data/dataset_splits/grouped/all/` (**`0` ride-date overlap** across splits):

| Split | Clips | Ride Dates | Night | Twilight | Day |
|---|---:|---:|---:|---:|---:|
| Train | `2,999` | `53` | `470` | `470` | `2,059` |
| Val | `635` | `11` | `100` | `18` | `517` |
| Test | `636` | `11` | `101` | `82` | `453` |

## Scripts
- `analyze_videos.py` — extracts brightness, optical-flow movement, and YOLO traffic density stats into gitignored `video_stats.csv`.
- `create_grouped_splits.py` — generates leak-free ride-date-grouped `train/val/test` splits.
- `create_splits.py` — legacy clip-level stratified splitter (kept for reference; replaced by grouped splits).
- `environment.yml` — Conda environment reference (`helmet_cam_data`).

See [dataset_stratification.md](../docs/experiments/dataset_stratification.md) for full details.
