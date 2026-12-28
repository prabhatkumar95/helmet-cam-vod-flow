"""
Coarse directional & distribution-level metrics for evaluating smooth full-frame
focus-direction heatmaps (no exact bounding-box or single-pixel requirement).

All functions operate on 2D float32 arrays `(H, W)` with non-negative values.
"""

from typing import Dict, Tuple

import numpy as np


def normalize_distribution(heatmap: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a non-negative 2D heatmap into a probability distribution summing to 1."""
    arr = np.maximum(np.asarray(heatmap, dtype=np.float32), 0.0)
    total = float(arr.sum())
    if total <= eps:
        return np.full_like(arr, 1.0 / max(arr.size, 1), dtype=np.float32)
    return arr / total


def make_center_gaussian(h: int, w: int, sigma_frac: float = 0.20) -> np.ndarray:
    """Smooth full-frame Gaussian prior centered at `(w/2, h/2)`."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    sx = max(w * sigma_frac, 1.0)
    sy = max(h * sigma_frac, 1.0)
    g = np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2)).astype(np.float32)
    return normalize_distribution(g)


def center_of_mass(heatmap: np.ndarray) -> Tuple[float, float]:
    """Return `(x, y)` probability-weighted center of mass in pixel coordinates."""
    p = normalize_distribution(heatmap)
    h, w = p.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return float((p * x).sum()), float((p * y).sum())


def com_distance_pct_diag(heatmap: np.ndarray, target_xy: Tuple[float, float]) -> float:
    """Euclidean distance from heatmap center-of-mass to target `(x, y)` as % of image diagonal."""
    h, w = heatmap.shape[:2]
    diag = float(np.hypot(w, h))
    mx, my = center_of_mass(heatmap)
    return 100.0 * float(np.hypot(mx - target_xy[0], my - target_xy[1])) / max(diag, 1e-6)


def grid_distribution(heatmap: np.ndarray, rows: int = 3, cols: int = 3) -> np.ndarray:
    """Aggregate a full-frame heatmap into coarse `(rows, cols)` directional probability bins."""
    p = normalize_distribution(heatmap)
    h, w = p.shape
    out = np.zeros((rows, cols), dtype=np.float32)
    for ri in range(rows):
        y0, y1 = int(ri * h / rows), int((ri + 1) * h / rows)
        for ci in range(cols):
            x0, x1 = int(ci * w / cols), int((ci + 1) * w / cols)
            out[ri, ci] = float(p[y0:y1, x0:x1].sum())
    return out


def point_to_grid_cell(xy: Tuple[float, float], h: int, w: int, rows: int = 3, cols: int = 3) -> Tuple[int, int]:
    """Map pixel coordinate `(x, y)` to a `(row, col)` coarse direction bin."""
    x, y = xy
    ci = int(np.clip(x / max(w, 1) * cols, 0, cols - 1))
    ri = int(np.clip(y / max(h, 1) * rows, 0, rows - 1))
    return ri, ci


def topk_direction_hit(
    heatmap: np.ndarray,
    target_xy: Tuple[float, float],
    k: int = 1,
    rows: int = 3,
    cols: int = 3,
) -> bool:
    """Check whether the target's coarse direction bin is in the heatmap's top-k bins."""
    h, w = heatmap.shape[:2]
    target_cell = point_to_grid_cell(target_xy, h, w, rows=rows, cols=cols)
    grid = grid_distribution(heatmap, rows=rows, cols=cols).ravel()
    top_idxs = np.argsort(grid)[::-1][:k]
    target_idx = target_cell[0] * cols + target_cell[1]
    return int(target_idx) in top_idxs


def pearson_cc(pred: np.ndarray, ref: np.ndarray) -> float:
    """Pearson correlation coefficient between two 2D maps."""
    a = np.asarray(pred, dtype=np.float32).ravel()
    b = np.asarray(ref, dtype=np.float32).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom <= 1e-8:
        return 0.0
    return float((a * b).sum() / denom)


def similarity_sim(pred: np.ndarray, ref: np.ndarray) -> float:
    """Histogram intersection / similarity (SIM) in [0, 1] between two normalized distributions."""
    p = normalize_distribution(pred)
    q = normalize_distribution(ref)
    return float(np.minimum(p, q).sum())


def kl_divergence(pred: np.ndarray, ref: np.ndarray, eps: float = 1e-6) -> float:
    """KL(ref || pred) between probability distributions (lower is better)."""
    p = normalize_distribution(pred) + eps
    q = normalize_distribution(ref) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float((q * np.log(q / p)).sum())


def fuse_attention_with_motion(
    attention_map: np.ndarray,
    motion_residual: np.ndarray,
    motion_weight: float = 0.35,
    confidence_multiplier: float = 1.0,
) -> np.ndarray:
    """
    Softly blend a smooth RGB attention map with an ego-compensated residual motion map.

    Both maps are normalized to probability distributions so neither dominates by raw scale.
    `confidence_multiplier` (from SOTIF disturbance flag) scales down the motion cue during
    bumps or unreliable ego-motion fits.
    """
    att_p = normalize_distribution(attention_map)
    mot_p = normalize_distribution(motion_residual)
    eff_w = float(np.clip(motion_weight * confidence_multiplier, 0.0, 1.0))
    return normalize_distribution((1.0 - eff_w) * att_p + eff_w * mot_p)


def direction_summary(
    heatmap: np.ndarray,
    target_xy: Tuple[float, float],
    rows: int = 3,
    cols: int = 3,
) -> Dict:
    """Compute directional agreement summary for one heatmap vs. a reference point."""
    mx, my = center_of_mass(heatmap)
    return {
        "com_xy": [round(mx, 1), round(my, 1)],
        "com_error_pct_diag": round(com_distance_pct_diag(heatmap, target_xy), 2),
        "top1_hit_3x3": bool(topk_direction_hit(heatmap, target_xy, k=1, rows=rows, cols=cols)),
        "top2_hit_3x3": bool(topk_direction_hit(heatmap, target_xy, k=2, rows=rows, cols=cols)),
    }
