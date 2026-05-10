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
- **EDA Notebook**: `optical_flow/vod/notebooks/eda/video_stats_analysis.ipynb`
