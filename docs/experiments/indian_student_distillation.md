# Experiment Log: Indian 10-Class Student Distillation (Sequential 2-Pass RTX 3090 Recipe)
**Date**: 2027-01-01
**Status**: Recipe frozen & CPU-verified (`--dry-run` + unit tests). **GPU run pending — the results table below contains NO fabricated metrics.**

## Goal
Replace the two-model teacher stack (`yolo11x` + `yolov8x-worldv2`) on the real-time path with a **single distilled 10-class student** that natively covers all `FUSED_CLASSES` (`person, bicycle, car, motorcycle, bus, truck, auto_rickshaw, handcart, cow, dog`), so the pipeline runs with `world_model=None` at production latency.

## Methodology — sequential 2-pass recipe (RTX 3090, co-tenancy safe)

### Pass 1 — Extract distillation dataset
[`src/training/extract_distill_dataset.py`](../../src/training/extract_distill_dataset.py) runs the teachers (`yolo11x` + `yolov8x-worldv2`) over the leak-free corpus splits and writes a YOLO-format dataset:

- Output tree: `data/cache/distill_indian_10cls/` with `images/{train,val,test}/`, `labels/{train,val,test}/`, and `indian_helmet_10cls.yaml` (10 classes in `FUSED_CLASSES` order).
- **Labels are kept UNMERGED**: a rider (`person`) and their `motorcycle`/`bicycle` stay as **separate ground-truth boxes**. Rider merging is deliberately deferred to **tracking time**, where [`merge_rider_with_twowheeler()`](../../src/features/fused_tracker.py) runs inside `fuse_and_pack_detections(..., merge_riders=True)` every frame.
  - *Rationale*: baking merged union boxes into training labels would (a) destroy the person/motorcycle distinction the tracker's rider-merge logic depends on for pedestrians vs. riders, (b) freeze one heuristic's geometry into the student, and (c) starve the `person` class of training signal exactly where it matters (riders). Keeping labels atomic lets the same student serve both merged two-wheeler tracks and standalone pedestrian tracks.
- Teacher inference is chunked and resumable; budget **< 4.5 GB VRAM** so it can co-run on the shared RTX 3090.

### Pass 2 — Train the student
[`src/training/train_indian_student.py`](../../src/training/train_indian_student.py) fine-tunes `yolo11s` (or `yolo11n`) on the extracted dataset:

- `build_train_kwargs()` fixes RTX 3090 co-tenancy-safe defaults: `amp=True`, `cos_lr=True`, `close_mosaic=5`, `cache=False`, `seed=42`, `deterministic=True`, `batch=16`, `imgsz=640`, `patience=6`, `device="0"`.
- `--dry-run` prints the exact training plan JSON + estimated VRAM and exits 0 **with zero `torch`/`ultralytics` imports** (CPU-only, no weights/dataset needed) — used in CI and unit tests.
- Real mode resets the CUDA peak-memory counter, trains (unless `--eval-only`), evaluates `best.pt` on `split="test"`, copies it to `--export-best` (creating the parent dir), and records peak VRAM (MiB), overall `mAP@50` / `mAP@50-95`, per-class `AP@50` (explicitly highlighting `auto_rickshaw`, `motorcycle`, `person`, `handcart`, `cow`, `dog`), and FP16 inference latency (`ms/frame`, `FPS`) into `<out-dir>/metrics.json`.
- Budget: `estimate_vram_gb("yolo11s.pt", 16, 640) ≈ 4.8 GB` → keep **< 5.5 GB** total (AMP + no-cache + modest batch).

### Pipeline hand-off (no config change needed)
[`src/features/pipeline.py`](../../src/features/pipeline.py) auto-detects the student in `_load_models()` via `_is_indian_10cls_model()` (`"auto_rickshaw"` in `model.names`, dict or list). When true, `_run_detector()` calls `_predict(self.model, bgr, classes=None)` — **no COCO `TRAFFIC_ROAD_CLASSES` restriction** — so all 10 fused classes (`auto_rickshaw=6`, `handcart=7`, `cow=8`, `dog=9` included) pass through cleanly from the single student with `world_model=None`. Mock (`detector_fn`) mode remains 100% ML-import-free.

## Exact CLI Reproduction (RTX 3090)
```bash
conda activate helmet_cam_data   # env with ultralytics 8.4.x + torch (cu12x)
cd /home/prabhat-kumar/ssd/Projects/helmet-cam-vod-flow

# 0) CPU-only sanity: plan + VRAM estimate, zero GPU imports (must exit 0)
python src/training/train_indian_student.py --dry-run

# 1) Pass 1 — teacher extraction (< 4.5 GB VRAM); see extract_distill_dataset.py --help
#    for the frozen split/stride flags; writes data/cache/distill_indian_10cls/indian_helmet_10cls.yaml
python src/training/extract_distill_dataset.py

# 2) Pass 2 — train + test eval + export (< 5.5 GB VRAM)
python src/training/train_indian_student.py \
    --data-yaml data/cache/distill_indian_10cls/indian_helmet_10cls.yaml \
    --base-model yolo11s.pt \
    --out-dir runs/indian_student \
    --export-best weights/student/yolo11s_indian.pt \
    --epochs 25 --batch 16 --imgsz 640 --workers 4 --patience 6 --device 0

# 2b) Re-eval/re-export an existing run without retraining
python src/training/train_indian_student.py --eval-only \
    --out-dir runs/indian_student --export-best weights/student/yolo11s_indian.pt

# 3) The pipeline picks it up automatically (fast/balanced preset resolves
#    weights/student/yolo11s_indian.pt first; _is_indian_10cls_model -> all classes, world_model=None)
python -m unittest tests.test_pipeline_mock -v   # CPU-only regression for the hand-off logic
```

## VRAM Budget (shared RTX 3090)
| Stage | Tooling | Budget | Notes |
| :--- | :--- | ---: | :--- |
| Pass 1 extract | `yolo11x` + `yolov8x-worldv2` teachers | **< 4.5 GB** | chunked, resumable; do not run alongside Pass 2 |
| Pass 2 train | `yolo11s` @ batch 16, imgsz 640, AMP | **< 5.5 GB** | heuristic anchor 4.8 GB (`estimate_vram_gb`) |

## Results (held-out `test` split) — PENDING GPU RUN
| Metric | Teacher stack (`yolo11x` + world) | Student `yolo11s` | Student `yolo11n` |
| :--- | :--- | :--- | :--- |
| `mAP@50` | — | *pending* | *pending* |
| `mAP@50-95` | — | *pending* | *pending* |
| `AP@50` `auto_rickshaw` | — | *pending* | *pending* |
| `AP@50` `motorcycle` | — | *pending* | *pending* |
| `AP@50` `person` | — | *pending* | *pending* |
| `AP@50` `handcart` | — | *pending* | *pending* |
| `AP@50` `cow` | — | *pending* | *pending* |
| `AP@50` `dog` | — | *pending* | *pending* |
| FP16 latency (ms/frame / FPS) | — | *pending* | *pending* |
| Peak train VRAM (MiB) | — | *pending* | *pending* |

> All cells above stay `pending` until the GPU run completes; fill from `runs/indian_student/metrics.json` (no values are pre-filled or estimated).

## Learnings
- *(to be filled after the GPU run — negative results included, per repo documentation rules)*
- Pre-verified on CPU: `--dry-run` plan prints and exits 0 with zero `torch`/`ultralytics` imports; `build_train_kwargs()` defaults and the `_is_indian_10cls_model()` hand-off are covered by [`tests/test_pipeline_mock.py`](../../tests/test_pipeline_mock.py).
