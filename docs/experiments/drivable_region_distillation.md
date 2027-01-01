# Experiment Log: Drivable-Region Distillation (Fused SAM 2.1 + SegFormer-B0 Silver Masks → Binary Indian Drivable SegFormer-B0)
**Date**: 2027-01-01
**Status**: **Completed & verified on RTX 3090** (commit `3c10738`; test IoU **`0.8248`**, Dice **`0.8728`**, FP16 **`5.4 ms`/frame = `185.0 FPS`**, peak VRAM **`2,625.4 MiB`**; exported to `weights/student/segformer_b0_indian_drivable/`).

## Goal
Distill the slow two-teacher drivable-road stack (point-prompted `SAM 2.1` + zero-shot Cityscapes `SegFormer-B0`) into a **single fast binary `SegFormer-B0`** that predicts Indian-road `drivable_road` directly (`class 0 = background`, `class 1 = drivable_road`). The student replaces both teachers on the real-time path: one `5.4 ms` forward pass per frame instead of a SAM prompt + a Cityscapes forward + a CPU fuse, with the fuse-time sanity heuristics (night-glare collapse, painted-stripe collapse) baked into the training labels instead of run at inference.

> Note on provenance: all numbers below come from `runs/drivable_segformer/metrics.json` (the sole committed source of truth for this run). A frame-level zero-shot-vs-student benchmark table is **deliberately omitted** here because no such measurement exists in the repo — see *Learnings*.

## Methodology — sequential 4-pass, VRAM-safe recipe ([`src/training/train_drivable_segformer.py`](../../src/training/train_drivable_segformer.py))

The script runs four sequential passes over the existing leak-free `distill_indian_10cls` frames (`data/cache/distill_indian_10cls/`), each pass sized to fit the shared RTX 3090 alongside co-tenanted jobs:

1. **Pass 1 (GPU)** — point-prompted `SAM 2.1` (`sam2.1_t.pt`) road masks via [`SAMRoadSegmenter`](../../src/features/drivable_area.py) (`default_road_prompt_points`: 4 positive lower-corridor anchors + 3 negative sky/canopy anchors) → raw masks cached under `data/cache/drivable_fused_segformer/raw_sam/`.
2. **Pass 2 (GPU)** — zero-shot Cityscapes `SegFormer-B0` (`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`) road masks via [`SegFormerRoadSegmenter`](../../src/features/drivable_area.py) (class `0 = road`) → raw masks cached under `data/cache/drivable_fused_segformer/raw_sf/`.
3. **Pass 3 (CPU)** — [`fuse_drivable_masks()`](../../src/features/drivable_area.py) fuses the two raw masks per frame with center-corridor sanity (`collapse_thresh=0.35`, `drop_thresh=0.25`), handling both night-glare SAM collapse and painted-stripe SegFormer collapse; usable uint8 PNG masks saved under `data/cache/drivable_fused_segformer/masks/`. Passes 1–2 are **resumable**: existing PNGs under `raw_sam/` / `raw_sf/` are skipped, so re-runs only compute what is missing.
4. **Pass 4 (GPU)** — fine-tune the binary `SegFormer-B0` (FP16 AMP, `batch=16`, `lr=6e-5`, proc `512×288`) on the fused silver masks, evaluate IoU/Dice on the held-out `test` split, and export `best` to `weights/student/segformer_b0_indian_drivable/` (`config.json` `id2label`: `0=background`, `1=drivable_road`; `model.safetensors` + `preprocessor_config.json`, loadable offline via `AutoImageProcessor` / `SegformerForSemanticSegmentation`).

### Fuse statistics (how much teacher agreement survived)

| Split | `sam_preferred` | `sf_fallback_sam_collapse` | `sam_fallback_sf_collapse` | `drop_both_collapsed` | Usable | Processed | Usable % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `791` | `240` | `239` | `103` | **`1,270`** | `1,373` | `92.5%` |
| `val` | `223` | `36` | `26` | `15` | **`285`** | `300` (`--max-val 300` cap) | `95.0%` |
| `test` | `233` | `34` | `26` | `7` | **`293`** | `300` (`--max-test 300` cap) | `97.7%` |

- `sam_preferred` share of usable masks: **`62.3%`** train, **`78.2%`** val, **`79.5%`** test — SAM 2.1 dominates label quality once both teachers agree, while the two fallback branches keep the night-glare and painted-stripe failure modes in-distribution for the student.
- Arithmetic checks out exactly: `791+240+239 = 1,270` (+ `103` dropped = `1,373`); `223+36+26 = 285` (+ `15` = `300`); `233+34+26 = 293` (+ `7` = `300`).
- Upstream frame source: `data/cache/distill_indian_10cls/` holds `1,373` / `1,374` / `1,370` frames for `train` / `val` / `test` (see [`indian_student_distillation.md`](indian_student_distillation.md)); this run consumes all `1,373` train frames and the first `300` of `val`/`test` per the `--max-val`/`--max-test` caps.

## Exact CLI Reproduction (RTX 3090)
```bash
conda activate helmet_cam_data   # env with torch (cu12x) + transformers
cd /home/prabhat-kumar/ssd/Projects/helmet-cam-vod-flow

# Full 4-pass pipeline — every flag below equals the committed run's defaults,
# so the bare invocation reproduces runs/drivable_segformer/metrics.json exactly:
python src/training/train_drivable_segformer.py

# Explicit equivalent (identical configuration):
python src/training/train_drivable_segformer.py \
    --data-dir data/cache/distill_indian_10cls \
    --out-dir data/cache/drivable_fused_segformer \
    --runs-dir runs/drivable_segformer \
    --export-dir weights/student/segformer_b0_indian_drivable \
    --max-train 1373 --max-val 300 --max-test 300 \
    --epochs 6 --batch 16 --lr 6e-5 --proc-w 512 --proc-h 288

# Resume-friendly: passes 1–2 skip existing PNGs under
#   data/cache/drivable_fused_segformer/{raw_sam,raw_sf}/
# so an interrupted run just continues where it stopped.
```

## Results (held-out `test` split — `293` fused silver masks)
| Metric | Value |
| :--- | ---: |
| **Test IoU** | **`0.8248`** |
| **Test Dice** | **`0.8728`** |
| Test loss | `0.1907` |
| Best val IoU (epoch `6`) | `0.8218` |
| Train time (pass 4, `6` epochs) | `67.0 s` |
| Peak VRAM (pass 4) | **`2,625.4 MiB`** |
| FP16 inference latency | **`5.4 ms`/frame (`185.0 FPS`)** |
| Export | `weights/student/segformer_b0_indian_drivable/` (commit `3c10738`) |

### Per-epoch history (full 6-epoch run, `runs/drivable_segformer/metrics.json`)
| Epoch | Train loss | Val loss | Val IoU | Val Dice |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `0.3713` | `0.2689` | `0.7945` | `0.8543` |
| 2 | `0.2339` | `0.2436` | `0.8117` | `0.8687` |
| 3 | `0.2026` | `0.2297` | `0.7966` | `0.8435` |
| 4 | `0.1788` | `0.2190` | `0.8082` | `0.8569` |
| 5 | `0.1614` | `0.2222` | `0.8180` | `0.8635` |
| 6 | `0.1492` | `0.2192` | **`0.8218`** | `0.8689` |

- Val IoU peaked at epoch `6` (`0.8218`), essentially flat from epoch `2` onward (`0.8117` → `0.8218` over 4 epochs); `6` epochs at `67 s` total train time is the efficient operating point.
- Test IoU (`0.8248`) ≥ best val IoU (`0.8218`): the `300`-frame test cap and fused-label ceiling make this a tightly-bound estimate, not a sign of leakage (splits are ride-date-grouped and leak-free upstream).

## Integration (all-student real-time path)
- [`src/visualization/run_indian_stack_demo.py`](../../src/visualization/run_indian_stack_demo.py) runs the **entire** demo stack on distilled Indian students only: actor detection/segmentation from `weights/student/yolo11s_seg_indian.pt` (10 classes, `classes=None`) and drivable-road segmentation from this export (`class 1 = drivable_road`), with `transformers` imported lazily inside the segmenter wrapper (CPU `--help` stays ML-import-free).
- Per frame it runs the student SegFormer every `--drivable-stride` frames (default `2`, cached raw mask), then cheap CPU [`subtract_actor_masks()`](../../src/features/drivable_area.py) carves the student's own instance masks out of the cached mask, and [`compute_corridor_open_ratio()`](../../src/features/drivable_area.py) + [`render_drivable_overlay()`](../../src/features/drivable_area.py) render the L/C/R open-corridor mini-bar and translucent drivable carpet — so the corridor stats stay frame-synced with the 360° Rider Focus Bubble HUD.
- The Cityscapes-flavored `SegFormerRoadSegmenter` (class `0 = road`) is **not** reused at runtime; the demo has its own `IndianDrivableSegmenter` for the binary Indian export.

## Learnings (Honest Findings & Known Gaps)
- **Fusion labels are the whole game:** the two fallback branches (`479` train frames where exactly one teacher collapsed: `240` + `239`) teach the student to keep predicting drivable road through night-glare SAM collapse and painted-stripe SegFormer collapse — the exact failure modes that motivated the fuse in the first place.
- **One forward pass, no prompts:** at `5.4 ms` (`185.0 FPS`) the student removes SAM point-prompting, the Cityscapes forward, and the CPU fuse from the real-time budget, at `2,625.4 MiB` peak VRAM — safe for co-tenancy on the shared RTX 3090.
- **Omitted benchmark (flagged):** no zero-shot frame-level benchmark (Cityscapes SegFormer or SAM vs. student, per-frame IoU on the test split) is recorded anywhere in the repo, so none is claimed here; the committed numbers are the `metrics.json` figures above only.
- **Label ceiling:** silver labels inherit teacher errors (SAM prompt sensitivity, Cityscapes road semantics vs. Indian unpaved shoulders); a small human-audited mask subset is the clean next measurement before trusting per-frame corridor numbers in production.

## Planned Next Step
- **Fine-tune the drivable student on Indian Driving Dataset (IDD)-style imagery** to close the domain gap between fused silver labels and in-the-wild Indian roads (unpaved shoulders, mixed surface markings, monsoon glare). This is a planned direction only — no IDD artifacts, splits, or metrics exist in this repo yet, and none are claimed above.
