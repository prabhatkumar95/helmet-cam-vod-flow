# Experiment Log: Optical Flow Fusion Baseline (Subset 100)
**Date**: 2026-12-27

## Hypothesis / Goal
Establish a reproducible end-to-end training and evaluation baseline on the stratified `100` subset using the cached RGB + Farneback optical flow features and YOLOv8n-generated VRU pseudo-labels (`person=0, bicycle=1, motorcycle=3`, `conf=0.35`).

## Methodology
- **Pseudo-labels**: [generate_pseudo_labels.py](../../src/features/generate_pseudo_labels.py) — `99 / 99` valid videos (`2` corrupt HEVC videos empty), `86,624` frames labeled (`55,148` positive / `63.7%`).
- **Model**: [vod_model.py](../../src/models/vod_model.py) — frozen `YOLOv8n` backbone (`model.model[:10]`, P5/SPPF `256ch`) fused with a 3-layer CNN `FlowEncoder` (`128ch`), `1×1` conv fusion, global average pool, and binary classifier (`192,514` trainable / `1,465,170` total params).
- **Config & Scripts**: [default.yaml](../../config/base/default.yaml), [train.py](../../src/training/train.py), [evaluate.py](../../src/evaluation/evaluate.py).

## Run: `smoke_100_stride30` (Pipeline Sanity Check)
- **Settings**: `--stride 30 --epochs 2 --batch-size 32` (`1,990` train / `450` val / `450` test pairs), AMP enabled, class-weighted CrossEntropy (`[1.41, 0.78]`), AdamW + cosine LR.
- **Test Metrics (epoch 2, `runs/smoke_100_stride30/eval_test.json`)**:
  - **Overall**: Accuracy `0.8200` | Precision `0.9223` | Recall `0.8156` | **F1 `0.8657`** | **ROC-AUC `0.9121`**
  - Confusion matrix: `TN=108, FP=22, FN=59, TP=261`
  - Breakdown:
    - `day` (`n=240`, pos `0.85`): F1 `0.9208` | AUC `0.8999`
    - `night_or_dark` (`n=210`, pos `0.56`): F1 `0.7538` | AUC `0.8989`
    - `high_movement` (`n=240`): F1 `0.9053` | AUC `0.8954`
    - `low_movement` (`n=210`): F1 `0.7982` | AUC `0.9305`
    - `high_traffic` (`n=300`): F1 `0.8861` | AUC `0.8634`
    - `low_traffic` (`n=150`): F1 `0.7833` | AUC `0.9220`

## Key Learnings & Caveats
- End-to-end training & evaluation completed in **51s** on RTX 3090 (~`4.5 it/s` @ `bs=32`).
- **Circularity caveat**: Because `VODFusionModel` uses a frozen `YOLOv8n` backbone and the Stage-1 pseudo-labels come from `YOLOv8n` itself, this baseline primarily measures how well the pooled P5+flow head recovers `YOLOv8n`'s VRU presence signal. Next experiments should:
  1. Run a controlled **RGB-only ablation** (`--no-flow`) vs. RGB+Flow at the same stride/epochs to test whether Farneback flow adds lift (especially on `night_or_dark` / `high_movement`).
  2. Move beyond `yolov8n` self-labels (e.g., stronger detector like `yolov8x`/manual annotations, or **motion-aware risk/proximity targets** combining the stored VRU boxes with optical flow).
- `day` and `night_or_dark` have nearly identical AUC (`0.8999` vs `0.8989`), so the lower night F1 (`0.7538`) is largely driven by threshold / base-rate shift (`0.85` vs `0.56` positive rate).
