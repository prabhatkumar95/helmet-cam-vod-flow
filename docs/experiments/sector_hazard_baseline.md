# Experiment Log: 5×2 Sector-Hazard Baseline & End-to-End Latency
**Date**: 2026-12-28

## Goal
Build and evaluate the lane-free **5×2 forward egocentric hazard sector baseline** (combining `PyrLK` + `RAFT-Small` FP16 + Epipolar Sampson + 8-DoF Homography on head turns + SOTIF confidence gating) across all **`20` held-out leak-free `test` clips** (`300` frames, `3,000` sectors), measuring both **alert-rate suppression** and **end-to-end latency**.

## Methodology
- **Code**: [sector_hazard.py](../../src/features/sector_hazard.py), [eval_sector_baseline.py](../../src/evaluation/eval_sector_baseline.py), [test_sector_hazard.py](../../tests/test_sector_hazard.py) (`32 / 32` unit tests passing in `0.067s`).
- **Held-out `test` split (`0` ride-date overlap)**: `4` `steady_day`, `5` `head_turn`, `3` `shake_or_bump`, `6` `night_glare_traffic`, `2` `dense_mixed_traffic` (`15` pairs/clip @ ~`15 FPS`).
- **Artifacts (gitignored)**: `runs/sector_baseline/report.json`, `runs/sector_baseline/latency_and_suppression.png`.

## Alert-Rate Suppression (`score >= 0.65`)
| Slice (`n` clips) | Raw Flow | 2-DoF Median | 8-DoF Homography | Hybrid | **Hybrid + SOTIF** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`overall` (`20`)** | 70.2% | 42.8% | 31.8% | 7.6% | **6.0%** (`-91.5%` vs raw) |
| `steady_day` (`4`) | 71.5% | 36.7% | 30.8% | 14.0% | **12.0%** |
| `head_turn` (`5`) | 59.2% | 15.9% | 12.7% | 6.5% | **5.5%** |
| `shake_or_bump` (`3`) | 97.6% | 88.7% | 57.8% | 14.0% | **9.8%** |
| `night_glare_traffic` (`6`) | 59.2% | 34.2% | 30.7% | 3.0% | **2.4%** |
| `dense_mixed_traffic` (`2`) | 87.0% | 79.0% | 46.3% | 1.3% | **0.0%** |

- **Disturbance flags**: `steady=207`, `head_turn=65`, `severe_shake_or_bump=26` (`8.7%`), `high_parallax=2`.
- **Directional motion tags** (`3,000` sectors): `none=1,873`, `parallel=480`, `crossing_in=394`, `approaching_or_oncoming=253`.

## End-to-End Latency Breakdown (`640×480`, RTX 3090, FP16)
| Stage | Mean (ms) | p50 (ms) | p95 (ms) | FPS |
| :--- | ---: | ---: | ---: | ---: |
| `decode_resize` | 4.19 | 3.51 | 6.74 | 238.6 |
| `pyrlk_cpu` | 6.62 | 6.20 | 9.24 | 151.0 |
| `raft_small_gpu` (FP16) | 13.12 | 12.53 | 15.90 | 76.2 |
| `ego_comp_and_sectors` | **23.62** | 22.88 | 29.71 | 42.3 |
| **`total_e2e`** | **47.55** | **46.22** | **57.38** | **21.0** |

## Honest Scientific Catch (Weak-Reference VRU Check)
- Against static `YOLOv8n` VRU sectors (`613` VRU / `2,387` non-VRU):
  - `VRU recall`: `raw=68.7%`, `median=37.4%`, `homography=31.8%`, `hybrid=6.5%`
  - `Non-VRU alert rate`: `raw=70.6%`, `median=44.2%`, `homography=31.8%`, `hybrid=7.8%`
- **Why `hybrid` had similar VRU vs. non-VRU rates at `0.65`**:
  1. Static `YOLOv8n` presence includes stopped/parallel VRUs (not *crossing/approaching hazards*) while omitting open-set Indian-road actors (autos, handcarts, animals).
  2. Threshold `0.65` (`~5.2 px` Sampson error) is overly strict for subtle moving VRUs — causing `0.0%` alerts in `dense_mixed_traffic` and `2.4%` in `night_glare`.
- **Next high-leverage steps**:
  1. **Gold human-verified hazard labels** on the `20` held-out `test` clips (labeling *which sectors actually contain a moving/crossing/approaching hazard*) so thresholds can be calibrated via PR/ROC curves instead of eyeballing `0.65`.
  2. **Speed up `ego_comp_and_sectors` (`23.6 ms` = 50% of total latency)**: reuse `PyrLK`'s `H/F` or move the Sampson calculation to PyTorch GPU tensor ops (projected `21 FPS → ~38+ FPS`).
