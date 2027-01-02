"""Drivable-region estimation: SAM 2.1 point-prompted vs SegFormer Cityscapes.

Provides:
  - Pure-CPU helpers: ``default_road_prompt_points``, ``subtract_actor_masks``,
    ``compute_corridor_open_ratio``, ``render_drivable_overlay``
  - Pure-CPU geometric road ribbon: ``fit_road_ribbon``, ``RoadRibbonSmoother``,
    ``render_road_ribbon`` — a calm, continuous road envelope that flows
    smoothly behind vehicles instead of jagged pixel cutouts
  - Pure-CPU BEV road corridor: ``fit_bev_road_corridor``,
    ``BEVRoadCorridorSmoother`` — parallel edges fitted directly in BEV
    meters (no perspective V-cone flare), with temporal smoothing
  - Lazy GPU wrappers: ``SAMRoadSegmenter`` (``sam2.1_t.pt``) and
    ``SegFormerRoadSegmenter`` (``nvidia/segformer-b0-finetuned-cityscapes-1024-1024``)

``torch``, ``ultralytics``, and ``transformers`` stay strictly lazy inside the
GPU wrapper classes so CPU tests import with zero ML overhead.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_CITYSCAPES_SEGFORMER = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"


def default_road_prompt_points(
    img_w: int,
    img_h: int,
    include_negatives: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(points_xy, labels)`` anchored on the immediate road ahead.

    Positive points (label ``1``) sit on the lower-center asphalt corridor just
    above the ego motorcycle/speedometer region. Optional negative points
    (label ``0``) sit in the upper sky/canopy strip to suppress bleed.
    """
    pos = [
        [0.36 * img_w, 0.78 * img_h],
        [0.50 * img_w, 0.76 * img_h],
        [0.64 * img_w, 0.78 * img_h],
        [0.50 * img_w, 0.66 * img_h],
    ]
    labels = [1, 1, 1, 1]
    if include_negatives:
        neg = [
            [0.20 * img_w, 0.12 * img_h],
            [0.50 * img_w, 0.10 * img_h],
            [0.80 * img_w, 0.12 * img_h],
        ]
        pos.extend(neg)
        labels.extend([0, 0, 0])
    return np.asarray(pos, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def subtract_actor_masks(
    road_mask: np.ndarray,
    actor_polys_xy: Sequence[np.ndarray],
) -> np.ndarray:
    """Carve out actor instance polygons from a binary ``(H, W)`` road mask."""
    free = (np.asarray(road_mask) > 0).astype(np.uint8)
    for poly in actor_polys_xy:
        pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(free, [pts], 0)
    return free


def fuse_drivable_masks(
    sam_mask: np.ndarray,
    sf_mask: np.ndarray,
    collapse_thresh: float = 0.35,
    drop_thresh: float = 0.25,
) -> Tuple[Optional[np.ndarray], str]:
    """Fuse SAM 2.1 and SegFormer-B0 road masks using center-corridor sanity.

    Returns ``(binary_uint8_mask_or_None, source_tag)`` where ``source_tag`` is
    one of ``"sam_preferred"``, ``"sf_fallback_sam_collapse"``,
    ``"sam_fallback_sf_collapse"``, or ``"drop_both_collapsed"``.
    """
    sm = (np.asarray(sam_mask) > 0).astype(np.uint8)
    sf = (np.asarray(sf_mask) > 0).astype(np.uint8)
    sc = compute_corridor_open_ratio(sm)["CENTER"]
    fc = compute_corridor_open_ratio(sf)["CENTER"]

    if sc < drop_thresh and fc < drop_thresh:
        return None, "drop_both_collapsed"
    if sc < collapse_thresh and fc >= collapse_thresh:
        return sf, "sf_fallback_sam_collapse"
    if fc < collapse_thresh and sc >= collapse_thresh:
        return sm, "sam_fallback_sf_collapse"
    # Both healthy: prefer SAM 2.1 because it respects metal medians & unpaved curbs.
    return sm, "sam_preferred"


def compute_corridor_open_ratio(
    free_mask: np.ndarray,
    y_start_frac: float = 0.50,
    y_end_frac: float = 0.86,
) -> Dict[str, float]:
    """Fraction of free drivable pixels in LEFT / CENTER / RIGHT road sectors."""
    m = (np.asarray(free_mask) > 0).astype(np.float32)
    h, w = m.shape[:2]
    y0 = max(0, min(h - 1, int(round(h * y_start_frac))))
    y1 = max(y0 + 1, min(h, int(round(h * y_end_frac))))
    band = m[y0:y1, :]
    c1 = int(round(w * 0.33))
    c2 = int(round(w * 0.67))
    return {
        "LEFT": round(float(band[:, :c1].mean()) if c1 > 0 else 0.0, 3),
        "CENTER": round(float(band[:, c1:c2].mean()) if c2 > c1 else 0.0, 3),
        "RIGHT": round(float(band[:, c2:].mean()) if w > c2 else 0.0, 3),
    }


def render_drivable_overlay(
    bgr: np.ndarray,
    free_mask: np.ndarray,
    actor_polys_xy: Optional[Sequence[np.ndarray]] = None,
    alpha: float = 0.36,
    road_color: Tuple[int, int, int] = (180, 220, 40),
    edge_color: Tuple[int, int, int] = (220, 255, 80),
) -> np.ndarray:
    """Blend a translucent free-drivable carpet and crisp boundary contour."""
    out = bgr.copy()
    mask = (np.asarray(free_mask) > 0).astype(np.uint8)
    if mask.shape[:2] != out.shape[:2]:
        mask = cv2.resize(mask, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)

    overlay = out.copy()
    overlay[mask > 0] = road_color
    out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, edge_color, 2, cv2.LINE_AA)

    if actor_polys_xy:
        for poly in actor_polys_xy:
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 2)
            if len(pts) >= 3:
                cv2.polylines(out, [pts], True, (255, 0, 255), 1, cv2.LINE_AA)
    return out


def fit_road_ribbon(
    road_mask: np.ndarray,
    min_row_frac: float = 0.42,
    max_row_frac: float = 0.96,
    n_samples: int = 16,
) -> Optional[np.ndarray]:
    """Fit a robust linear road-edge envelope from a binary ``(H, W)`` road mask.

    Scans ``n_samples`` horizontal rows from ``max_row_frac * H`` (near bottom)
    up to ``min_row_frac * H`` (horizon / far road). Each row whose road pixel
    count is at least ``max(20, 0.08 * W)`` contributes its outermost left &
    right road pixels. Left / right edges are fitted independently with a
    degree-1 ``np.polyfit`` plus one outlier-trimming refit (drop rows whose
    deviation exceeds ``1.5 * std``; refit when >= 4 rows remain), so a
    vehicle cutout in the middle of the mask never deforms the envelope.

    Returns a closed polygon ``pts`` of shape ``(2 * n_rows, 2)``
    (``dtype=np.float32``; left edge bottom->top, right edge top->bottom),
    or ``None`` when fewer than 4 valid rows exist.
    """
    mask = np.asarray(road_mask) > 0
    h, w = mask.shape[:2]
    if h < 4 or w < 18:
        return None

    y_bottom = int(min(h - 1, max_row_frac * h))
    y_top = int(max(0, min_row_frac * h))
    if y_bottom <= y_top:
        return None

    ys = np.unique(np.linspace(y_bottom, y_top, n_samples).astype(int))
    min_px = max(20, int(0.08 * w))
    rows: List[Tuple[float, float, float]] = []
    for y in ys:
        cols = np.flatnonzero(mask[int(y), :])
        if cols.size >= min_px:
            rows.append((float(y), float(cols[0]), float(cols[-1])))
    if len(rows) < 4:
        return None

    ry = np.array([r[0] for r in rows], dtype=np.float64)
    xl = np.array([r[1] for r in rows], dtype=np.float64)
    xr = np.array([r[2] for r in rows], dtype=np.float64)

    coef_l = np.polyfit(ry, xl, 1)
    coef_r = np.polyfit(ry, xr, 1)

    # Outlier trimming on BOTH edges: drop rows deviating > 1.5 * std, refit.
    resid_l = xl - np.polyval(coef_l, ry)
    resid_r = xr - np.polyval(coef_r, ry)
    keep = np.ones(len(ry), dtype=bool)
    std_l = float(resid_l.std())
    std_r = float(resid_r.std())
    if std_l > 1e-6:
        keep &= np.abs(resid_l) <= 1.5 * std_l
    if std_r > 1e-6:
        keep &= np.abs(resid_r) <= 1.5 * std_r
    if int(keep.sum()) >= 4:
        coef_l = np.polyfit(ry[keep], xl[keep], 1)
        coef_r = np.polyfit(ry[keep], xr[keep], 1)

    left = np.polyval(coef_l, ry)
    right = np.polyval(coef_r, ry)

    # Sanity: enforce left < right - 16, then clamp into the image.
    right = np.maximum(right, left + 16.0)
    left = np.clip(left, 0.0, w - 1.0)
    right = np.clip(right, 0.0, w - 1.0)

    # rows are top->bottom (np.unique ascending); left edge bottom->top.
    left_pts = np.stack([left[::-1], ry[::-1]], axis=1)
    right_pts = np.stack([right, ry], axis=1)
    return np.concatenate([left_pts, right_pts], axis=0).astype(np.float32)


class RoadRibbonSmoother:
    """EMA-smooths ``(N, 2)`` road-ribbon polygon vertices across frames.

    Holds the previous ribbon on brief ``None`` frames (up to ``hold_frames``)
    so a single dropped segmentation never flickers the HUD envelope.
    """

    def __init__(self, alpha: float = 0.25, hold_frames: int = 6):
        self.alpha = float(alpha)
        self.hold_frames = int(hold_frames)
        self._prev: Optional[np.ndarray] = None
        self._none_streak = 0

    def reset(self) -> None:
        """Cleanly forget the held ribbon (e.g. at the start of a new clip)."""
        self._prev = None
        self._none_streak = 0

    def update(self, poly: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if poly is None:
            self._none_streak += 1
            if self._prev is not None and self._none_streak <= self.hold_frames:
                return self._prev
            self.reset()
            return None
        poly = np.asarray(poly, dtype=np.float32)
        if self._prev is None or self._prev.shape != poly.shape:
            out = poly.copy()
        else:
            out = self.alpha * poly + (1.0 - self.alpha) * self._prev
        self._prev = out
        self._none_streak = 0
        return out


def project_road_edges_to_bev(
    ribbon_poly: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    max_abs_lat_m: float = 10.5,
) -> Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]]:
    """Project a fitted ``(2*N, 2)`` road-ribbon polygon into BEV ``(lat_m, fwd_m)`` edges.

    Returns ``(left_edge_bev, right_edge_bev)`` ordered near -> far, or ``None``.
    """
    if ribbon_poly is None:
        return None
    pts = np.asarray(ribbon_poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4 or len(pts) % 2 != 0:
        return None
    from src.visualization.bev_renderer import project_ground_point

    n = len(pts) // 2
    left_img = pts[:n]            # bottom -> top
    right_img = pts[n:][::-1]     # reverse top -> bottom so both go bottom -> top

    def _proj(seq: np.ndarray) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for x, y in seq:
            lat_m, fwd_m = project_ground_point(float(x), float(y), img_w, img_h)
            lat_m = float(np.clip(lat_m, -max_abs_lat_m, max_abs_lat_m))
            out.append((lat_m, float(fwd_m)))
        out.sort(key=lambda p: p[1])
        return out

    return _proj(left_img), _proj(right_img)


def fit_bev_road_corridor(
    road_mask: Optional[np.ndarray],
    img_w: int,
    img_h: int,
    min_row_frac: float = 0.42,
    max_row_frac: float = 0.96,
    n_samples: int = 16,
    min_width_m: float = 4.0,
    max_width_m: float = 11.5,
    max_slope: float = 0.30,
    fwd_min_m: float = -2.0,
    fwd_max_m: float = 26.0,
    n_out: int = 16,
) -> Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]]:
    """Fit a parallel road corridor directly in BEV meters.

    Projecting the *image-space* mask boundary pixels through
    ``project_ground_point`` produces a flared V-cone artifact: far rows
    collapse to a narrow pixel span, so the projected edges converge
    radially instead of staying parallel. This fit instead samples a handful
    of image rows, projects the *outermost valid pixel per row* to ground
    meters, and fits two straight parallel edges around the median lane
    center:

    - per sampled row: ``x_l``/``x_r`` are the outermost ``road_mask`` pixels
      (rows must carry at least ``max(20, 8% of W)`` lit pixels)
    - per row: ``project_ground_point`` on both endpoints gives
      ``(lat_l, fwd_l)`` and ``(lat_r, fwd_r)``; keep rows with a sane width
      (2.5-16 m) ahead of the ego (``fwd > 0.5``)
    - ``road_w`` = median row width clamped to ``[min_width_m, max_width_m]``
    - ``slope``/``intercept`` come from a 1st-degree polyfit of row centers
      vs. forward distance, clamped to ``[-max_slope, max_slope]`` and
      ``[-0.5*road_w, 0.5*road_w]``
    - edges are sampled at ``n_out`` depths from ``fwd_min_m`` to
      ``fwd_max_m`` and are guaranteed parallel (constant width)

    Returns ``(left_bev, right_bev)`` as lists of ``(x_m, fwd_m)`` tuples,
    or ``None`` when fewer than 3 rows project validly (mask too sparse /
    camera not seeing road).

    ``project_ground_point`` is imported lazily so this module keeps its
    pure-CPU import profile.
    """
    if road_mask is None:
        return None
    mask = np.asarray(road_mask)
    if mask.ndim != 2 or mask.size == 0:
        return None

    img_w = int(img_w)
    img_h = int(img_h)
    if img_w <= 0 or img_h <= 0:
        return None
    if mask.shape != (img_h, img_w):
        # Forgiving: accept a downsampled mask (keeps callers simple).
        mask = cv2.resize(mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)

    from src.visualization.bev_renderer import project_ground_point  # lazy

    row_start = int(min_row_frac * img_h)
    row_end = int(max_row_frac * img_h)
    if row_end <= row_start:
        return None
    n_samples = max(2, int(n_samples))
    rows = np.unique(np.linspace(row_end, row_start, n_samples).astype(int))[::-1]

    min_row_pixels = max(20, int(0.08 * img_w))
    widths: List[float] = []
    fwds: List[float] = []
    centers: List[float] = []
    for y in rows:
        xs = np.flatnonzero(mask[y] > 0)
        if xs.size < min_row_pixels:
            continue
        lat_l, fwd_l = project_ground_point(float(xs[0]), float(y), img_w, img_h)
        lat_r, fwd_r = project_ground_point(float(xs[-1]), float(y), img_w, img_h)
        if not (
            np.isfinite(lat_l) and np.isfinite(lat_r)
            and np.isfinite(fwd_l) and np.isfinite(fwd_r)
        ):
            continue
        width = lat_r - lat_l
        fwd = 0.5 * (fwd_l + fwd_r)
        if not (2.5 <= width <= 16.0) or not (fwd > 0.5):
            continue
        widths.append(float(width))
        fwds.append(float(fwd))
        centers.append(float(0.5 * (lat_l + lat_r)))

    if len(widths) < 3:
        return None

    road_w = float(np.clip(np.median(widths), min_width_m, max_width_m))
    fwds_arr = np.asarray(fwds, dtype=float)
    centers_arr = np.asarray(centers, dtype=float)
    if np.allclose(fwds_arr, fwds_arr[0]):
        slope = 0.0
        intercept = float(np.median(centers_arr))
    else:
        slope, intercept = (float(v) for v in np.polyfit(fwds_arr, centers_arr, 1))
    slope = float(np.clip(slope, -max_slope, max_slope))
    intercept = float(np.clip(intercept, -0.5 * road_w, 0.5 * road_w))

    left_bev: List[Tuple[float, float]] = []
    right_bev: List[Tuple[float, float]] = []
    for f in np.linspace(fwd_min_m, fwd_max_m, int(n_out)):
        c = slope * float(f) + intercept
        left_bev.append((c - 0.5 * road_w, float(f)))
        right_bev.append((c + 0.5 * road_w, float(f)))
    return left_bev, right_bev


class BEVRoadCorridorSmoother:
    """Temporal EMA + hold-last-good smoother for BEV corridor edges.

    The fitted corridor is noisy frame-to-frame (mask flicker, per-row
    projection jitter). This keeps the on-screen road stable:

    - EMA on both edge arrays with ``alpha`` (higher = snappier)
    - on ``None`` (fit failed), hold the previous corridor for up to
      ``hold_frames`` consecutive frames, then drop it (returns ``None``)
    - ``reset()`` clears state (e.g. between clips)

    ``update(edges)`` takes/returns ``(left_bev, right_bev)`` as lists of
    ``(x_m, fwd_m)`` tuples, mirroring :func:`fit_bev_road_corridor`.
    """

    def __init__(self, alpha: float = 0.18, hold_frames: int = 8):
        self.alpha = float(alpha)
        self.hold_frames = int(hold_frames)
        self._prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._none_streak = 0

    def reset(self) -> None:
        """Cleanly forget the held corridor (e.g. at the start of a new clip)."""
        self._prev = None
        self._none_streak = 0

    @staticmethod
    def _to_tuples(arr: np.ndarray) -> List[Tuple[float, float]]:
        return [(float(a), float(b)) for a, b in arr]

    def update(
        self, edges: Optional[Tuple[Sequence[float], Sequence[float]]]
    ) -> Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]]:
        if edges is None:
            self._none_streak += 1
            if self._prev is not None and self._none_streak <= self.hold_frames:
                left, right = self._prev
                return self._to_tuples(left), self._to_tuples(right)
            self.reset()
            return None
        left = np.asarray(edges[0], dtype=np.float32)
        right = np.asarray(edges[1], dtype=np.float32)
        if (
            self._prev is None
            or self._prev[0].shape != left.shape
            or self._prev[1].shape != right.shape
        ):
            out = (left.copy(), right.copy())
        else:
            prev_l, prev_r = self._prev
            out = (
                self.alpha * left + (1.0 - self.alpha) * prev_l,
                self.alpha * right + (1.0 - self.alpha) * prev_r,
            )
        self._prev = out
        self._none_streak = 0
        return self._to_tuples(out[0]), self._to_tuples(out[1])


def render_road_ribbon(
    bgr: np.ndarray,
    ribbon_poly: Optional[np.ndarray],
    alpha: float = 0.16,
    fill_color: Tuple[int, int, int] = (220, 200, 120),
    edge_color: Tuple[int, int, int] = (240, 230, 160),
) -> np.ndarray:
    """Blend a calm translucent road ribbon with subtle left/right guide lines.

    ``ribbon_poly`` follows :func:`fit_road_ribbon` layout: left edge
    bottom->top in the first half, right edge top->bottom in the second half.
    Only the two long edges are stroked (thin, anti-aliased) — no harsh
    neon horizontal cutoffs at the top/bottom. ``None`` returns a copy.
    """
    out = bgr.copy()
    if ribbon_poly is None:
        return out
    pts = np.asarray(ribbon_poly, dtype=np.int32).reshape(-1, 2)
    n = len(pts) // 2
    if n < 2:
        return out

    overlay = out.copy()
    cv2.fillPoly(overlay, [pts], fill_color)
    out = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)

    left_edge = pts[:n]        # bottom -> top
    right_edge = pts[n:]       # top -> bottom
    cv2.polylines(out, [left_edge], False, edge_color, 1, cv2.LINE_AA)
    cv2.polylines(out, [right_edge], False, edge_color, 1, cv2.LINE_AA)
    return out


class SAMRoadSegmenter:
    """Zero-shot road segmenter using Ultralytics ``SAM`` with road anchor points."""

    def __init__(self, weights: str = "sam2.1_t.pt", device: str = "0"):
        from ultralytics import SAM

        self.model = SAM(weights)
        self.device = device

    def predict_road_mask(self, bgr: np.ndarray, include_negatives: bool = True) -> np.ndarray:
        """Return a binary uint8 ``(H, W)`` road mask for ``bgr``."""
        h, w = bgr.shape[:2]
        pts, lbls = default_road_prompt_points(w, h, include_negatives=include_negatives)
        res = self.model.predict(
            bgr,
            points=pts.tolist(),
            labels=lbls.tolist(),
            device=self.device,
            verbose=False,
        )[0]
        if res.masks is None or res.masks.data is None or len(res.masks.data) == 0:
            return np.zeros((h, w), dtype=np.uint8)
        raw = res.masks.data[0].detach().cpu().numpy()
        mask = (raw > 0.5).astype(np.uint8)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask


class SegFormerRoadSegmenter:
    """Pretrained Cityscapes SegFormer road segmenter (class ``0 = road``)."""

    def __init__(
        self,
        model_id: str = DEFAULT_CITYSCAPES_SEGFORMER,
        device: str = "cuda",
        include_sidewalk: bool = False,
    ):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self._torch = torch
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.include_sidewalk = include_sidewalk
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(self.device)
        if self.device == "cuda":
            self.model = self.model.half()
        self.model.eval()

    def predict_road_mask(self, bgr: np.ndarray) -> np.ndarray:
        """Return a binary uint8 ``(H, W)`` road mask for ``bgr``."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        if self.device == "cuda":
            pixel_values = pixel_values.half()

        with self._torch.no_grad():
            logits = self.model(pixel_values=pixel_values).logits
            up = self._torch.nn.functional.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            pred = up.argmax(dim=1)[0].detach().cpu().numpy()

        if self.include_sidewalk:
            return ((pred == 0) | (pred == 1)).astype(np.uint8)
        return (pred == 0).astype(np.uint8)
