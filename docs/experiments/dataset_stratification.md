# Experiment Log: Dataset Stratification and Splitting
**Date**: 2026-05-10

## Hypothesis / Goal
The goal was to select a representative subset of 100 videos from the full 4283-video dataset. We want to ensure the subset covers diverse conditions:
- **Lighting**: Day vs Night/Dark (based on brightness median).
- **Movement**: Low vs High (based on optical flow magnitude median).
- **Traffic**: Low vs High (based on YOLO vehicle detection count median).

## Methodology
- **Script**: `data/create_splits.py`
- **Logic**: 
    1. Binned the full dataset into 8 categories (2x2x2 combinations of lighting, movement, and traffic).
    2. Performed stratified sampling to select a target of 100 videos.
    3. Split the selection into Train (70%), Val (15%), and Test (15%) sets, maintaining stratification where possible.
    4. Copied selected videos into `data/dataset_splits/`.

## Results
- **Full Dataset Size**: 4283 videos.
- **Category Distribution**:
    - `night_or_dark_low_movement_low_traffic`: 1221 (most frequent)
    - `day_low_movement_low_traffic`: 171 (least frequent)
- **Final Selection**: 100 videos.
- **Splits**:
    - **Train**: 69
    - **Val**: 15
    - **Test**: 16

## Key Learnings
- The dataset is heavily skewed towards "night/dark, low movement, low traffic" conditions (~28% of data).
- Stratification ensured that even the least frequent categories (like low-traffic day shots) are represented in the 100-video subset.
- Random splitting was used as a fallback for the 100-video subset because some categories had too few samples to satisfy strict stratification across three splits.

## Artifacts
- **Statistics**: `data/dataset_splits/selected_dataset_stats.csv`
- **EDA Notebook**: `notebooks/eda/video_stats_analysis.ipynb`

---

## Update (2026-12-27): Leak-Free Ride-Date-Grouped Split
Audit of the initial `100` clip split found **`10 / 14` val dates** and **`13 / 16` test dates** also appeared in `train` (`6` shared between `val` and `test`), allowing same-commute leakage.

- **Script**: [create_grouped_splits.py](../../data/create_grouped_splits.py) (`seed=42`, drops `13` corrupt all-zero rows, uses recording-hour `light_cond`, annealed swap balancing across clip count & night share).
- **Outputs**: `data/dataset_splits/grouped/all/{train,val,test,full_stats}.csv` + `split_summary.json` (gitignored, zero `.mp4` copies).
- **Result (`4,270` valid clips, `75` unique ride dates, `0` overlap)**:
  - **Train**: `2,999` clips (`53` dates, `470` night / `470` twilight / `2,059` day)
  - **Val**: `635` clips (`11` dates, `100` night / `18` twilight / `517` day)
  - **Test**: `636` clips (`11` dates, `101` night / `82` twilight / `453` day)
