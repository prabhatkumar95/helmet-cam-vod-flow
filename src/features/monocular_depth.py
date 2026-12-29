"""
Monocular depth estimation helper (`Depth Anything V2 Small`) for the
depth-enhanced Tesla-style Rider Surround BEV HUD.

Converts predicted relative inverse depth into smooth approximate forward
distance in meters (`[min_dist_m, max_dist_m]`) so actors are placed by visual
depth rather than only bounding-box bottom-edge position.

Clearly labeled `APPROX. MONOCULAR DEPTH` — single-camera depth is still
relative/pseudo-metric unless calibrated with known camera intrinsics/scale.
"""

from typing import Tuple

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
) -> np.ndarray:
    """
    Map a Depth Anything V2 relative inverse-depth map (higher = closer) to
    smooth pseudo-metric forward distance in meters, clamped to `[min_dist_m, max_dist_m]`.
    """
    arr = np.asarray(inv_depth, dtype=np.float32)
    p2, p98 = np.percentile(arr, [2.0, 98.0])
    if p98 - p2 <= 1e-6:
        return np.full(arr.shape, 0.5 * (min_dist_m + max_dist_m), dtype=np.float32)
    norm = np.clip((arr - p2) / (p98 - p2), 0.0, 1.0)
    # Inverse-depth curve: near objects (norm ~1) -> min_dist_m; far objects (norm ~0) -> max_dist_m
    dist = scale_k / (norm + eps + scale_k / max_dist_m)
    return np.clip(dist, min_dist_m, max_dist_m).astype(np.float32)


class DepthAnythingEstimator:
    """Lazy wrapper around `depth-anything/Depth-Anything-V2-Small-hf` (FP16 on CUDA)."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf", device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_half = self.device.type == "cuda"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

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
        return relative_inv_depth_to_meters(inv_d, min_dist_m=min_dist_m, max_dist_m=max_dist_m)
