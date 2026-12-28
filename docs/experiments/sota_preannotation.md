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

---

## Fusion & Re-Score Against Fused SOTA Teacher
**Date**: 2026-12-28 | **Code**: [fuse_silver_labels.py](../../src/features/fuse_silver_labels.py), [rescore_sectors_sota.py](../../src/evaluation/rescore_sectors_sota.py), [test_fuse_silver_labels.py](../../tests/test_fuse_silver_labels.py) (`35 / 35` tests passing).

### Fused Silver Manifest (`runs/gold_preannotations/fused_silver_test.json`)
- **Total boxes**: **`4,476`** across `300` held-out `test` frames (`4,300` `yolo11x` + `176` deduplicated `yoloworld_x` non-COCO).
- **Synonym merge + override**: Merged `tuk tuk` / `auto rickshaw` / `e-rickshaw` → **`auto_rickshaw`**, overriding **`128` mislabeled COCO `truck`/`car`/`bus` boxes** (`truck: 373 → 302`, `car: 1530 → 1488`, `bus: 124 → 109`).
- **Final classes**: `car=1,488`, `person=1,417`, `motorcycle=882`, `truck=302`, `auto_rickshaw=165`, `bus=109`, `bicycle=102`, `dog=6`, `handcart=5`.
- **Human verification artifacts (gitignored)**: `runs/gold_preannotations/verify_sheet.csv` + `runs/gold_preannotations/verify_contact_sheet.png` (20 clips × peak frame, `M0..M4` / `N0..N4` sector labels).

### Threshold Sweep vs. Static Fused Boxes (`3,000` sectors)
| Method | `vs_fused_vru` AUC / AP (`pos=32.2%`) | `vs_fused_all_actors` AUC / AP (`pos=50.8%`) |
| :--- | :---: | :---: |
| `raw` | `0.4649` / `0.3013` | `0.4519` / `0.4766` |
| `median` | `0.4396` / `0.2868` | `0.3883` / `0.4292` |
| `homography` | `0.4635` / `0.3038` | `0.4303` / `0.4565` |
| **`hybrid`** | `0.4694` / **`0.3154`** | `0.4442` / **`0.4808`** |
| **`hybrid_eff`** | **`0.4698`** / `0.3150` | **`0.4487`** / `0.4794` |

### Key Learnings (Negative Result Preserved)
- **Visual proof that static-box occupancy ≠ dynamic hazard** (from `verify_contact_sheet.png`):
  - Residual flow **correctly spikes on actual cross-traffic/cut-in hazards** (`Creta N1=1.00`, `auto N4=1.00`, `rider cut-in N4=1.00`, `Swiggy night scooter N1=0.69`, `night cab N2=1.00`).
  - Residual flow **correctly stays quiet (`0.02–0.13`) on stopped bumper-to-bumper night/day traffic**, which static YOLO marks as `positive` (`AUC → 0.47`).
  - Conversely, **empty near-field zebra crossings** under fast riding still create parallax spikes (`N2=0.94`) with zero actors — motivating **object-gated / road-plane-masked residual scoring** and **human-verified dynamic-hazard labels** in `verify_sheet.csv`.
