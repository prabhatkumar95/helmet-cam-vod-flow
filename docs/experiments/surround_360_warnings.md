# Approximate 360° Rider Surround Memory & Calm 3-Tier Warnings (2026-12-29)

## Objective
Extend the Tesla-style BEV Rider Surround HUD with two ADAS/SOTIF essentials designed specifically for dense Indian mixed traffic on a single helmet camera:
1. **Approximate temporal 360° memory (`SurroundMemory360`)** — keeps passed or shoulder-checked actors alive for `3.2 s` as translucent, decaying **ghost** icons drifting behind the ego bike and rotating with estimated `PyrLK` head-yaw. Visually separated from the bright live forward camera cone so unobserved blind spots are never misrepresented as live detections.
2. **Calm 3-tier warning engine (`WarningEngine`)** — avoids siren fatigue in dense traffic using multi-frame hysteresis (`persist_frames=3`), per-track cooldown (`2.5 s`), bump suppression (`bump_or_shock` caps at Tier 1), and stopped-congestion suppression (`Tier 0`):
   - **Tier 0 (`CLEAR`)**: Silent ambient tracking.
   - **Tier 1 (`CHECK LEFT/CENTER/RIGHT`)**: Soft amber directional arc around ego bike (silent heads-up).
   - **Tier 2 (`ALERT: LEFT/CENTER/RIGHT`)**: Pulsing coral-red arc + bottom-edge feed bar for fast-closing / crossing actors inside the ego corridor (`|lat_m| <= 2.2 m`, `fwd_m <= 9.0 m`).

---

## Implementation
- **`src/features/surround_memory.py`** — pure Python/NumPy `SurroundMemory360`, `WarningEngine`, `WarningState`, and `actor_sector`.
- **`src/visualization/bev_renderer.py`** — added `render_surround_360_hud()` (ego-centered `−10 m..+28 m` view, live forward cone vs. shaded memory zone, directional 3-tier arcs, translucent ghost icons).
- **`src/visualization/run_surround_360_demo.py`** — runs `--merge-riders`, `YOLO11x + YOLOWorld-X` (`--world-stride 3`), `Depth Anything V2 Small` (`--depth-stride 2`), `SurroundMemory360`, and `WarningEngine` across `4 × 15 s` (`900` steps) held-out `test` clips.

---

## Verified `60 s` Run (`4 × 15 s`, `900` steps, `43.97s` wall time)

| Slice (`225` frames each) | Tier 0 (silent) | Tier 1 (amber check) | Tier 2 (red alert) | Mean / Max Ghosts |
|---|---:|---:|---:|---:|
| `steady_day` | `118` | `96` | `11` (`4.9%`) | `23.9 / 34` |
| `head_turn_day_or_any` | `55` | `162` | `8` (`3.6%`) | `23.3 / 41` |
| `night_glare_traffic` | `144` | `74` | `7` (`3.1%`) | `15.6 / 34` |
| `dense_mixed_traffic` | `112` | `105` | `8` (`3.6%`) | `33.6 / 54` |
| **Total (`900` frames)** | **`429` (`47.7%`)** | **`437` (`48.6%`)** | **`34` (`3.8%`)** | — |

**Key takeaway:** Even across 60 seconds of dense Indian junctions, night glare, and head turns, Tier-2 active alerts fire on only **`3.8%` of frames** — calm and actionable instead of spamming the rider.

---

## Rider Focus Bubble (`filter_rider_focus`, `--compare-focus`)
Mimics how a real rider ignores distant/peripheral traffic and tracks only a small actionable bubble:
- Range gate: `fwd_m ∈ [-6, 15] m`, `|lat_m| <= 7.5 m`.
- Keeps **top-6 live actors** (prioritizing `approaching`/`crossing_in`, then nearest distance) + **top-5 freshest/nearest memory ghosts** (`confidence >= 0.25`).

Snapshot clutter reduction across `runs/surround_360_focus_compare/preview_grid.png`:

| Slice | Full 360 (`live + ghosts`) | Rider Focus Bubble (`live + ghosts`) | Reduction | Warning Preserved |
|---|---:|---:|---:|---|
| `steady_day` | `12 + 29` (`41`) | **`5 + 5` (`10`)** | **`−75.6%`** | `ALERT: CENTER` |
| `head_turn_day_or_any` | `10 + 35` (`45`) | **`5 + 5` (`10`)** | **`−77.8%`** | `ALERT: CENTER` |
| `night_glare_traffic` | `9 + 9` (`18`) | **`5 + 3` (`8`)** | **`−55.6%`** | `ALERT: CENTER` |
| `dense_mixed_traffic` | `13 + 32` (`45`) | **`6 + 5` (`11`)** | **`−75.6%`** | `ALERT: RIGHT` |

---

## Committed Asset & Tests
- Portfolio GIF: [`docs/assets/surround_360_demo.gif`](../assets/surround_360_demo.gif) (3-pane comparison: `RGB | Full 360 | Rider Focus Bubble` across 4 held-out `test` clips).
- Unit tests (`tests/test_surround_memory.py`): **`18` tests**.
- Full test suite: **`178 / 178` passing**.
