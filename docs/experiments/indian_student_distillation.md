# Experiment Log: Indian 10-Class Student Distillation (Sequential 2-Pass RTX 3090 Recipe)
**Date**: 2027-01-01
**Status**: **Completed & verified on RTX 3090** (`4,117` frames, `30,045` boxes, `0` ride-date overlap; both `yolo11s-indian` and `yolo11n-indian` exported under `weights/student/`).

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

## VRAM Budget vs. Measured (shared RTX 3090)
| Stage | Tooling | Budget | Measured Peak VRAM |
| :--- | :--- | ---: | ---: |
| Pass 1a extract | `yolo11x` (`batch=16`, FP16) | **< 4.5 GB** | **`795.5 MiB`** |
| Pass 1b extract | `yolov8x-worldv2` (`batch=16`, FP16) | **< 4.5 GB** | **`1,023.5 MiB`** |
| Pass 2 train | `yolo11n` @ batch 16, imgsz 640, AMP | **< 5.5 GB** | **`2,294.5 MiB`** |
| Pass 2 train | `yolo11s` @ batch 16, imgsz 640, AMP | **< 5.5 GB** | *`541.3 MiB` eval-only (train run exited before write due to nested path; fixed)* |

## Dataset Summary (`data/cache/distill_indian_10cls/`, `0` ride-date overlap)
- `350` clips/split × up to `4` frames/clip (`sample_every_sec=10.0`, `conf=0.25`, `bottom_mask_y=295`, unmerged labels).
- **`train`**: `1,373` frames / `7,669` boxes (`day=459, night=461, twilight=453`; `auto_rickshaw=269`).
- **`val`**: `1,374` frames / `11,348` boxes (`day=915, night=390, twilight=69`; `auto_rickshaw=465`).
- **`test`**: `1,370` frames / `11,028` boxes (`day=669, night=380, twilight=321`; `auto_rickshaw=442`).
- Rare-class warning (`test < 30` boxes): `handcart=21`, `dog=18`, `cow=4`.

## Results (held-out `test` split — `1,370` images, `11,028` boxes)
| Metric | `yolo11s-indian` (25 ep) | `yolo11n-indian` (25 ep) |
| :--- | ---: | ---: |
| `mAP@50` (all 10 classes) | **`0.4870`** | `0.4134` |
| `mAP@50-95` (all 10 classes) | **`0.3571`** | `0.2979` |
| Precision / Recall | `0.6114` / **`0.4877`** | **`0.7449`** / `0.3738` |
| `AP@50` `car` (`3,523` boxes) | **`0.8062`** | `0.7634` |
| `AP@50` `motorcycle` (`2,409` boxes) | **`0.8041`** | `0.7713` |
| `AP@50` `person` (`3,535` boxes) | **`0.7605`** | `0.6970` |
| `AP@50` **`auto_rickshaw`** (`442` boxes) | **`0.7547`** | `0.7154` |
| `AP@50` `truck` (`692` boxes) | **`0.5704`** | `0.5389` |
| `AP@50` `bus` (`213` boxes) | **`0.4608`** | `0.4559` |
| `AP@50` `bicycle` (`171` boxes) | **`0.3042`** | `0.1765` |
| `AP@50` `dog` (`18`, rare) | **`0.2723`** | `0.0008` |
| `AP@50` `handcart` (`21`, rare) | **`0.1371`** | `0.0148` |
| `AP@50` `cow` (`4`, rare) | `0.0000` | `0.0000` |
| FP16 latency (ms/frame / FPS, CUDA-synced) | **`3.42 ms` (`292.3 FPS`)** | `3.76 ms` (`265.8 FPS`) |

### Apples-to-Apples vs. COCO `yolov8n` (`conf=0.25, IoU=0.50`, `1,370` `test` images)
| Model | Latency (FP16) | All F1 (`P / R`) | Day F1 | **Night F1 (`R`)** | Twilight F1 | **`auto_rickshaw` F1 (`R`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8n` (COCO baseline) | `2.95 ms` (`339.2 FPS`) | `0.584` (`0.704 / 0.499`) | `0.587` | `0.540` (`0.452`) | `0.601` | **`0.000`** (`0 / 442`) |
| `yolo11n-indian` (student) | `3.76 ms` (`265.8 FPS`) | `0.667` (`0.688 / 0.647`) | `0.670` | `0.605` (`0.617`) | `0.698` | **`0.684`** (`332 / 442`, `75.1%`) |
| **`yolo11s-indian` (student)** | **`3.42 ms` (`292.3 FPS`)** | **`0.702` (`0.692 / 0.712`)** | **`0.705`** | **`0.643` (`0.670`)** | **`0.732`** | **`0.699`** (`348 / 442`, **`78.7%`**) |

> Measured against fused teacher silver labels (`runs/indian_student/comparison_test_1370.json`, `runs/indian_student/metrics.json`, `runs/indian_student_n/metrics.json`). Note: `yolo11s-indian` is **4.5× faster** than the dual `YOLO11x + YOLOWorld-X` teacher stack (`15.53 ms`) with zero CLIP text-encoder overhead.

## Learnings (Honest Findings & Known Failure Modes)
- **Big win on Indian traffic & night recall:** `yolo11s-indian` lifts overall F1 by **`+11.8 pts`** (`0.584 → 0.702`), night F1 by **`+10.3 pts`** (`0.540 → 0.643`), and recovers **`78.7%` of `auto_rickshaw`s** (including distant night detections) where COCO `yolov8n` gets **`0.0%`**.
- **Silver-label ceiling observed visually:** On a 564-frame pilot inspection and the `yolo11s-indian` test grid, close-cropped/rear-facing green-and-yellow auto-rickshaws occasionally get mislabeled as `bus`/`truck` by the teachers (`YOLOWorld-X` / `YOLO11x`), and the student inherits that exact overlap quirk. True real-world AP requires a small human-audited `test` subset (next step: `T11`).
- **Rare classes remain data-limited:** `cow` (`4` test boxes), `dog` (`18`), and `handcart` (`21`) remain noisy; scaling beyond the `350`-clip/split cap (`2,649` unused `train` clips remain!) or targeted rare-class mining is needed before claiming strong AP on those 3 classes.
- **Ego-bike masking edge case:** In parked garage shots, a wide ego speedometer box can start slightly above `bottom_mask_y=295`; adding a bottom-touching width filter is a clean follow-up.
- **Ultralytics 8.4 fixes applied to `train_indian_student.py`:** (1) pass `project=str(out_dir.resolve())` in real mode so weights don't nest under `runs/detect/`; (2) reload `best.pt` freshly and call `torch.cuda.synchronize()` before FP16 latency timing (avoids `RuntimeError: Inference tensors do not track version counter`).
- **Note on `yolo11s` vs `yolo11n` latency:** `yolo11s` (`3.42 ms`) edged out `yolo11n` (`3.76 ms`) in single-frame Python-loop timing due to CPU/launch overhead variance; batched throughput on `val` favored `yolo11n` (`0.8 ms` vs `1.4 ms` pure GPU inference).

## Instance Segmentation Extension: `SAM 2.1` Proxy Masks → `yolo11s-seg-indian`
Prompting `sam2.1_t.pt` with the distilled teacher boxes (plus automatic filtering of `329` wide bottom-touching ego-speedometer boxes) exported **`29,710 / 29,716` (`99.98%`) pixel-accurate masks** across all `4,117` frames in **`300.65 s`** (`1,327.2 MiB` peak VRAM) into `data/cache/distill_indian_10cls_seg/` (both **YOLO-Seg** and **COCO `instances_{train,val,test}.json`**).

Training `yolo11s-seg.pt` for `25` epochs (`batch=16, imgsz=640, AMP`, **`494.3 s`**, **`4,933.2 MiB`** peak VRAM) exported `weights/student/yolo11s_seg_indian.pt` and evaluated on the held-out `test` split (`1,370` images, `10,908` masks; `runs/indian_student_seg/metrics.json`):

| Metric | `yolo11s-indian` (Det-only) | `yolo11s-seg-indian` (Box) | `yolo11s-seg-indian` (Mask) |
| :--- | ---: | ---: | ---: |
| **`mAP@50` (all 10 classes)** | `0.4870` | **`0.4949` (`+0.79 pts`)** | **`0.4377`** |
| **`mAP@50-95` (all 10 classes)** | `0.3571` | **`0.3656` (`+0.85 pts`)** | **`0.2634`** |
| Precision / Recall | `0.6114` / **`0.4877`** | **`0.6509` (`+4.0 pts`)** / `0.4569` | `0.6387` / `0.4189` |
| `car` `AP@50` | `0.8062` | **`0.8097`** | `0.7593` |
| `motorcycle` `AP@50` | **`0.8041`** | `0.7900` | `0.6702` |
| `person` `AP@50` | `0.7605` | **`0.7685`** | `0.6476` |
| **`auto_rickshaw` `AP@50`** | **`0.7547`** | `0.7453` | **`0.7294`** |
| `truck` `AP@50` | `0.5704` | **`0.5810`** | `0.5002` |
| `bus` `AP@50` | `0.4608` | **`0.4637`** | `0.3842` |
| **`bicycle` `AP@50`** | `0.3042` | **`0.3728` (`+6.9 pts`)** | **`0.3063`** |
| `dog` `AP@50` *(18)* | `0.2723` | **`0.2832`** | `0.2514` |
| `handcart` `AP@50` *(21)* | **`0.1371`** | `0.1348` | `0.1287` |
| `cow` `AP@50` *(4)* | `0.0000` | `0.0000` | `0.0000` |
| FP16 latency (single-frame, CUDA-synced) | **`3.42 ms` (`292.3 FPS`)** | **`5.43 ms` (`184.0 FPS`)** | *(same forward pass)* |

- **Key takeaway:** Adding `SAM 2.1` instance-mask supervision + ego-speedometer filtering **beat detection-only `yolo11s-indian`** on box `mAP@50` (`+0.79`), box `mAP@50–95` (`+0.85`), Precision (`+4.0 pts`), and `bicycle` `AP@50` (`+6.9 pts`), while delivering clean pixel-level silhouettes at **`184 FPS`** (`5.43 ms`) on a single RTX 3090.
- **Note on directory symlinks:** Ultralytics resolves directory symlinks before mapping `/images/ → /labels/`. `src/training/export_sam_masks.py` now creates **per-file `.jpg` symlinks** so training reads the exported seg polygons cleanly with zero disk duplication.
