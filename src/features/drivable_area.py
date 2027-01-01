"""Drivable-region estimation: SAM 2.1 point-prompted vs SegFormer Cityscapes.

Provides:
  - Pure-CPU helpers: ``default_road_prompt_points``, ``subtract_actor_masks``,
    ``compute_corridor_open_ratio``, ``render_drivable_overlay``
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
