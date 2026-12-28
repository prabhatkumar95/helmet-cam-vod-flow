# Experiment Log: SOTA Pre-Annotation for Held-Out Indian Test Set
**Date**: 2026-12-28

## Goal
Replace `yolov8n` self-labeling with much stronger offline teachers (`yolo11x` + open-vocabulary `yolov8x-worldv2`) across all **`20` held-out leak-free `test` clips** (`300` frames, `conf=0.25`) to create silver annotations ready for fast human spot-verification into our gold test set.

## Methodology
- **Script**: [preannotate_gold_set.py](../../src/features/preannotate_gold_set.py)
- **GPU management**: Cleanly evicted `strata` via `workstation-broker` (`reserve_gpu_for_training` → `1,148 MiB` baseline), ran all 3 models in **`14s`** inference time, then called `release_gpu_reservation`.
- **Open-vocabulary Indian-road prompt list**: `person`, `pedestrian`, `bicycle`, `cyclist`, `motorcycle`, `scooter`, `auto rickshaw`, `tuk tuk`, `e-rickshaw`, `handcart`, `car`, `bus`, `truck`, `cow`, `dog`.
- **Artifacts (gitignored)**: `runs/gold_preannotations/test_silver_annotations.json`, `comparison_summary.json`, `sota_vs_yolov8n_grid.png`, and teacher weights under `weights/teachers/`.

## Quantitative Comparison (`300` held-out test frames, `conf=0.25`)
| Model | Total Boxes | Boxes / Frame | ms / Frame | Gain vs `yolov8n` | Non-COCO Actors |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`yolov8n`** (COCO baseline) | 3,149 | 10.50 | 5.98 | — | 0 |
| **`yolo11x`** (SOTA COCO) | **4,428** | **14.76** | 16.31 | **`+40.6%`** | 0 |
| **`yolov8x-worldv2`** (Open-Vocab) | 4,176 | 13.92 | **10.69** | **`+32.6%`** | **`201`** |

- **Non-COCO breakdown (`yolov8x-worldv2`)**: `tuk tuk=150`, `auto rickshaw=27`, `handcart=14`, `dog=6`, `e-rickshaw=4`.
- **Per-slice gain (`yolov8n → yolo11x / yoloworld_x`, non-COCO)**:
  - `steady_day` (`60` fr): `794 → 1,000 / 954` (`39` non-COCO)
  - `head_turn` (`75` fr): `1,000 → 1,367 / 1,289` (`38` non-COCO)
  - `shake_or_bump` (`45` fr): `213 → 259 / 287` (`32` non-COCO)
  - **`night_glare_traffic` (`90` fr)**: `733 →` **`1,187` (`+62%`)** `/ 1,052` (**`57` non-COCO!**)
  - **`dense_mixed_traffic` (`30` fr)**: `409 →` **`615` (`+50%`)** `/ 594` (`35` non-COCO)

## Key Learnings
1. **Night recall jumped `+62%`** with `yolo11x` (`733 → 1,187` boxes on `90` night frames), and `yolov8x-worldv2` surfaced **`201` non-COCO Indian-road actors** (e.g., Row 3 `night_glare 21:18`: `yolov8n=5` boxes vs. `yolo11x=12` vs. `yoloworld_x=18` including both auto-rickshaws!).
2. **Label-merging opportunity**: `yolov8x-worldv2` splits auto-rickshaws across `tuk tuk` (`150`), `auto rickshaw` (`27`), `e-rickshaw` (`4`), and occasionally labels close autos as `truck`. Merging the three-wheeler synonyms → `auto_rickshaw` and **combining `yolo11x` (best dense recall) + `yoloworld_x` non-COCO classes** produces the cleanest silver pre-annotations.
3. **Environment note**: `ultralytics` auto-installing `clip` hit base Python (`cp313`); installed `clip` (`--no-deps`) + `ftfy` + `regex` cleanly into `helmet_cam_data` (`cp310`) without modifying PyTorch.
