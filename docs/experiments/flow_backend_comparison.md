# Experiment Log: Optical Flow Backend Benchmark (Hard Indian Helmet-Cam Clips)
**Date**: 2026-12-27

## Goal
Compare **Farneback (CPU)** against **Sparse PyrLK (CPU)**, **RAFT-Small (GPU)**, and **RAFT-Large (GPU)** on hard multi-axis & night Indian helmet-cam clips (`5` clips × `8` pairs = **`40` pairs**, `640×480`) to see if learned/sparse flow fixes Farneback's curb-blur and night headlight-flicker failures.

## Methodology
- **Script**: [compare_flow_backends.py](../../src/visualization/compare_flow_backends.py)
- **Sample clips**: `head_turn_day` (`27-Sep-2024 08:07`), `high_parallax_day` (`19-Sep-2024 15:16`), `bump_morning` (`22-Nov-2024 08:15`), `night_turn_2124` (`26-Sep-2024 21:24`), `night_traffic_2000` (`11-Oct-2024 20:00`).
- **Artifacts**: `runs/flow_backend_cmp/flow_backends_grid.png` and `runs/flow_backend_cmp/metrics.json` (gitignored).
- **Hardware**: RTX 3090 (~`14 GB` free VRAM alongside `qwen3.5-9b`), `bottom_mask=0.18`.

## Overall Results (40 hard pairs, `640×480`)
| Backend | Device | ms / pair | FPS | Warp MAE ↓ | H Inliers ↑ | F Inliers ↑ | Epi Err ↓ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Farneback** | CPU | 42.3 | 23.7 | 8.18 | 0.610 | 0.781 | 0.51 px |
| **Sparse PyrLK** | CPU | **5.2** | **190.7** | n/a | 0.736 | 0.862 | 0.32 px |
| **RAFT-Small** (`8` iters) | GPU | **16.5** | **60.6** | 7.35 | **0.741** | 0.870 | 0.33 px |
| **RAFT-Large** (`12` iters) | GPU | 43.5 | 23.0 | **7.08** | 0.734 | **0.883** | **0.29 px** |

## Night Highlight (Where Farneback Collapsed)
| Clip | Farneback MAE / H_inl / Epi Err | **RAFT-Small** MAE / H_inl / Epi Err | **PyrLK** H_inl / Epi Err |
| :--- | :---: | :---: | :---: |
| `night_turn_2124` (`21:24`) | `8.22` / `0.647` / `0.532 px` | **`5.03` (`-39%`)** / **`0.886`** / **`0.129 px` (`-76%`)** | **`0.903`** / **`0.126 px`** |
| `night_traffic_2000` (`20:00`) | `7.71` / `0.566` / `0.700 px` | **`4.61` (`-40%`)** / **`0.796`** / **`0.284 px` (`-59%`)** | **`0.816`** / **`0.271 px`** |

## Key Learnings & Architecture Recommendation
1. **`RAFT-Small` strictly dominates Farneback**: **`2.6×` faster** (`60.6` vs `23.7 FPS`), **`-10%` lower warp MAE** overall (**`-39%` to `-40%` at night!**), **`+13.1 pts` higher Homography inliers**, and **`-35%` lower Sampson error**.
2. **`Sparse PyrLK` matches RAFT's ego-motion consensus at `191 FPS` on CPU** (`5.2 ms/pair`, `H_inl=0.736`, `F_inl=0.862`, `epi_err=0.32 px`).
3. **Recommended two-stage production pipeline**:
   - **Stage 1 (cheap ego-motion + SOTIF disturbance flag)**: `Sparse PyrLK` on CPU (`5.2 ms/frame`).
   - **Stage 2 (dense residual hazard field)**: on-the-fly `GPU RAFT-Small` (`16.5 ms/frame`, **no `550 GB` Farneback disk cache needed** when scaling to subset `500` or the full `4,270` clips!).
4. **Visual win**: On `head_turn_day (f=611)`, `RAFT-Large` + Epipolar Sampson residual suppresses the entire intersection (`0.07 px`) and cleanly silhouettes the moving yellow auto-rickshaw. On `high_parallax_day (f=669)`, RAFT eliminates Farneback's asphalt shattering (`H_inl: 0.43 → 0.67`, `F_inl: 0.75 → 0.90`).
5. **Caveat on `bump_morning` (`f=379`)**: `RAFT` gave slightly higher `warp_MAE` (`11.6` vs `11.1`) and lower `H_inl` (`0.365` vs `0.440`) because Farneback collapsed toward small noisy displacements on fast radial expansion, whereas RAFT tracked the true large forward-motion parallax (which a single 2D homography cannot fit — reinforcing the need for Epipolar/dual-plane modeling).
