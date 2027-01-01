"""
Monocular depth estimation helper (`Depth Anything V2 Small`) for the
depth-enhanced Tesla-style Rider Surround BEV HUD.

Converts predicted relative inverse depth into smooth approximate forward
distance in meters (`[min_dist_m, max_dist_m]`) so actors are placed by visual
depth rather than only bounding-box bottom-edge position.

Clearly labeled `APPROX. MONOCULAR DEPTH` — single-camera depth is still
relative/pseudo-metric unless calibrated with known camera intrinsics/scale.
"""

from typing import Optional, Tuple

import numpy as np


def sample_box_depth_m(
    depth_m_map: np.ndarray,
    xyxy: Tuple[float, float, float, float],
    fallback_m: float = 12.0,
) -> float:
    """
    Sample robust median forward distance (meters) from the lower-center torso
    region of a bounding box `(x1, y1, x2, y2)` to avoid sky/background edges.
    """
    h, w = depth_m_map.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    cx1 = int(np.clip(round(x1 + 0.25 * bw), 0, w - 1))
    cx2 = int(np.clip(round(x2 - 0.25 * bw), cx1 + 1, w))
    cy1 = int(np.clip(round(y1 + 0.35 * bh), 0, h - 1))
    cy2 = int(np.clip(round(y2 - 0.10 * bh), cy1 + 1, h))
    patch = depth_m_map[cy1:cy2, cx1:cx2]
    if patch.size == 0 or not np.any(np.isfinite(patch)):
        return float(fallback_m)
    val = float(np.nanmedian(patch))
    return val if np.isfinite(val) else float(fallback_m)


def relative_inv_depth_to_meters(
    inv_depth: np.ndarray,
    min_dist_m: float = 2.0,
    max_dist_m: float = 30.0,
    scale_k: float = 4.2,
    eps: float = 1e-3,
    p2_override: Optional[float] = None,
    p98_override: Optional[float] = None,
) -> np.ndarray:
    """
    Map a Depth Anything V2 relative inverse-depth map (higher = closer) to
    smooth pseudo-metric forward distance in meters, clamped to `[min_dist_m, max_dist_m]`.

    Optional `p2_override`/`p98_override` pin the normalization percentiles (e.g. to an
    EMA-smoothed scale from `DepthScaleNormalizer`) instead of recomputing them per frame.
    """
    arr = np.asarray(inv_depth, dtype=np.float32)
    if p2_override is not None and p98_override is not None:
        p2, p98 = float(p2_override), float(p98_override)
    else:
        p2, p98 = np.percentile(arr, [2.0, 98.0])
    if p98 - p2 <= 1e-6:
        return np.full(arr.shape, 0.5 * (min_dist_m + max_dist_m), dtype=np.float32)
    norm = np.clip((arr - p2) / (p98 - p2), 0.0, 1.0)
    # Inverse-depth curve: near objects (norm ~1) -> min_dist_m; far objects (norm ~0) -> max_dist_m
    dist = scale_k / (norm + eps + scale_k / max_dist_m)
    return np.clip(dist, min_dist_m, max_dist_m).astype(np.float32)


class DepthScaleNormalizer:
    """
    EMA-smoothed depth-range normalizer: computes the [p2, p98] inverse-depth
    percentiles strictly on the unmasked scene ROI (bottom mask excluded) and
    updates them via an exponential moving average so a transient huge bright
    foreground patch (close object entering frame) cannot re-scale the whole
    frame's meter mapping in a single frame.
    """

    def __init__(self, alpha: float = 0.15, bottom_mask_frac: float = 0.18):
        self.alpha = float(alpha)
        self.bottom_mask_frac = float(bottom_mask_frac)
        self._p2: Optional[float] = None
        self._p98: Optional[float] = None

    def reset(self) -> None:
        """Drop EMA state (e.g. at clip boundaries) so the next frame re-initializes."""
        self._p2 = None
        self._p98 = None

    def to_meters(
        self,
        inv_depth: np.ndarray,
        min_dist_m: float = 2.0,
        max_dist_m: float = 30.0,
    ) -> np.ndarray:
        """Convert a relative inverse-depth frame to meters using the EMA-smoothed scale."""
        arr = np.asarray(inv_depth, dtype=np.float32)
        h = arr.shape[0]
        roi = arr[: max(1, int(h * (1.0 - self.bottom_mask_frac))), :]
        p2_raw, p98_raw = (float(v) for v in np.percentile(roi, [2.0, 98.0]))
        if self._p2 is None or self._p98 is None:
            self._p2, self._p98 = p2_raw, p98_raw
        else:
            a = self.alpha
            self._p2 = a * p2_raw + (1.0 - a) * self._p2
            self._p98 = a * p98_raw + (1.0 - a) * self._p98
        return relative_inv_depth_to_meters(
            arr,
            min_dist_m=min_dist_m,
            max_dist_m=max_dist_m,
            p2_override=self._p2,
            p98_override=self._p98,
        )


def project_depth_actor_bev(
    cx: float,
    proj_x: float,
    fwd_m: float,
    img_w: int,
    area_growth_rate: float = 0.0,
    horizon_s: float = 0.7,
    half_fov_tan: float = 0.48,
    min_dist_m: float = 1.5,
    max_dist_m: float = 30.0,
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Depth-aware BEV projection for one actor: lateral meters from the box center,
    current depth, and a short-horizon projected BEV point that pulls the actor
    CLOSER in fwd_m when its image area is growing (approaching) or pushes it
    farther when shrinking. Pure geometry helper (no model/state).
    """
    lat_m = float(((cx - 0.5 * img_w) / max(0.5 * img_w, 1.0)) * fwd_m * half_fov_tan)
    clamped_g = float(np.clip(area_growth_rate, -1.5, 1.5))
    proj_fwd_m = float(np.clip(fwd_m * np.exp(-0.5 * clamped_g * horizon_s), min_dist_m, max_dist_m))
    proj_lat_m = float(((proj_x - 0.5 * img_w) / max(0.5 * img_w, 1.0)) * proj_fwd_m * half_fov_tan)
    return lat_m, fwd_m, (proj_lat_m, proj_fwd_m)


class DepthAnythingEstimator:
    """Lazy wrapper around `depth-anything/Depth-Anything-V2-Small-hf` (FP16 on CUDA)."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf", device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_half = self.device.type == "cuda"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        self._normalizer = DepthScaleNormalizer()

    def reset(self) -> None:
        """Reset the EMA depth-scale state (call at clip boundaries)."""
        self._normalizer.reset()

    def predict_meters(
        self,
        bgr: np.ndarray,
        min_dist_m: float = 2.0,
        max_dist_m: float = 30.0,
    ) -> np.ndarray:
        """Return a `(H, W)` float32 pseudo-metric depth map in meters aligned to `bgr`."""
        import cv2
        import torch

        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_half):
            pred = self.model(**inputs).predicted_depth
        inv_d = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )[0, 0].float().cpu().numpy()
        return self._normalizer.to_meters(inv_d, min_dist_m=min_dist_m, max_dist_m=max_dist_m)
