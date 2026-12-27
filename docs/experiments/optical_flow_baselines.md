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

---

## Run: Controlled Ablation — `ablation_100_stride10_flow` vs `ablation_100_stride10_rgb`
**Date**: 2026-12-27 | **Commit**: `bd50b5c`

### Hypothesis
Does adding the 3-layer CNN `FlowEncoder` (Farneback `(u, v)` flow) improve VRU classification over RGB-only (`--no-flow`), especially in `night_or_dark` or `high_movement` videos?

### Setup
- Identical config: `--stride 10 --epochs 10 --batch-size 32` (`5,964` train / `1,350` val / `1,350` test pairs), `seed=42`, AMP on, class weights `[1.404, 0.777]`, AdamW + cosine LR (`1e-3`).
- Artifacts: `runs/ablation_100_stride10_flow/` and `runs/ablation_100_stride10_rgb/` (gitignored).

### Test Results (`eval_test.json`)
| Model | Best Ep (Val F1) | Val Loss | Val AUC | Test Acc | Test P | Test R | Test F1 | Test AUC |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RGB + Flow** | 1 (`0.8505`) | 0.3946 | 0.9034 | 0.8319 | 0.9254 | **0.8265** | 0.8731 | 0.9163 |
| **RGB only** | 9 (`0.8241`) | 0.4901 | 0.8692 | **0.8363** | **0.9436** | 0.8148 | **0.8745** | **0.9347** |

**Per-condition Test Breakdown (`F1 / AUC`)**:
| Condition | `n` (pos rate) | RGB + Flow | RGB only |
| --- | :---: | :---: | :---: |
| `day` | 720 (0.84) | **0.9080** / 0.8959 | 0.8948 / **0.9162** |
| `night_or_dark` | 630 (0.54) | 0.8065 / 0.9127 | **0.8381** / **0.9323** |
| `high_movement` | 720 (0.78) | **0.8981** / 0.8925 | 0.8930 / **0.9100** |
| `low_movement` | 630 (0.60) | 0.8324 / 0.9370 | **0.8449** / **0.9547** |
| `high_traffic` | 900 (0.84) | 0.8867 / 0.8615 | **0.8890** / **0.9012** |
| `low_traffic` | 450 (0.42) | **0.8152** / 0.9318 | 0.8131 / **0.9338** |

### Learnings (Negative Result Preserved)
1. **Farneback flow did not beat RGB-only overall** under the current Stage-1 setup (`AUC 0.9163` vs `0.9347`, `F1 0.8731` vs `0.8745`). RGB-only beat RGB+Flow on **AUC in all 6 conditions**.
2. **Rapid overfitting from low video diversity**: Both runs hit their lowest `val_loss` / highest `val_auc` in **epochs 1–2** (`flow`: `val_loss=0.3671`, `AUC=0.9055` @ ep 2; `rgb`: `val_loss=0.3808`, `AUC=0.9018` @ ep 1), then degraded sharply (`val_loss` rising to `0.48–0.55`) while `train_loss` kept dropping (`0.45 → 0.30`). Sampling ~86 frames/video from only **69 unique videos** causes fast scene memorization.
3. **Checkpoint selection bug to fix**: Selecting `best.pt` by `val_f1` picked **epoch 9** for `rgb` (`val_auc=0.8692`, `val_loss=0.4901`) vs. **epoch 1** for `flow` (`val_auc=0.9034`, `val_loss=0.3946`). Select by `val_roc_auc` (or `val_loss`) instead, and add early stopping + data augmentation.
4. **Why flow hurt instead of helping**:
   - **Target mismatch**: Labels are static single-frame `YOLOv8n` presence (not motion/risk/approach).
   - **Uncompensated ego-motion**: Raw helmet-cam Farneback flow is dominated by rider/camera motion; subtracting global median/affine flow isolates moving road users.
   - **Spatial loss from `AdaptiveAvgPool2d`**: Global pooling destroys spatial correspondence between flow vectors and object regions.

