"""
Multi-axis ego-motion compensation utilities for helmet-mounted camera footage.

Given a dense optical flow field (u, v) between frame t and frame t+1, estimates
background camera motion caused by multi-axis rider/head motion (yaw pan, pitch/bump,
roll/lean, forward expansion) via RANSAC homography and produces an ego-compensated
residual flow field that isolates independently moving road users.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class EgoMotionEstimate:
    """Estimated frame-to-frame camera motion and diagnostic metrics."""

    homography: np.ndarray  # 3x3 mapping (x, y) at t -> (x', y') at t+1
    ego_flow: np.ndarray  # (H, W, 2) float32 predicted background flow
    residual_flow: np.ndarray  # (H, W, 2) float32 (flow - ego_flow)
    median_residual_flow: np.ndarray  # (H, W, 2) float32 translation-only baseline
    pan_px: float  # Horizontal shift at image center (yaw/pan proxy)
    tilt_px: float  # Vertical shift at image center (pitch/bump proxy)
    roll_deg: float  # In-plane rotation angle (lean/roll proxy)
    scale: float  # Radial zoom factor (>1 approaching / forward motion)
    inlier_ratio: float  # RANSAC background-consensus ratio
    raw_median_mag: float
    median_res_median_mag: float
    homography_res_median_mag: float
    disturbance_flag: str  # steady | head_turn | severe_shake_or_bump | unreliable_fit

    def to_dict(self) -> Dict:
        return {
            "pan_px": round(self.pan_px, 2),
            "tilt_px": round(self.tilt_px, 2),
            "roll_deg": round(self.roll_deg, 2),
            "scale": round(self.scale, 4),
            "inlier_ratio": round(self.inlier_ratio, 3),
            "raw_median_mag": round(self.raw_median_mag, 2),
            "median_res_median_mag": round(self.median_res_median_mag, 2),
            "homography_res_median_mag": round(self.homography_res_median_mag, 2),
            "disturbance_flag": self.disturbance_flag,
        }


def classify_disturbance(
    pan_px: float,
    tilt_px: float,
    roll_deg: float,
    inlier_ratio: float,
    pan_thresh: float = 12.0,
    tilt_thresh: float = 10.0,
    roll_thresh: float = 2.0,
    min_inlier_ratio: float = 0.35,
) -> str:
    """Simple, interpretable rule-based camera disturbance flag (SOTIF-style proxy)."""
    if inlier_ratio < min_inlier_ratio:
        return "unreliable_fit"
    if abs(tilt_px) >= tilt_thresh or abs(roll_deg) >= roll_thresh:
        return "severe_shake_or_bump"
    if abs(pan_px) >= pan_thresh:
        return "head_turn"
    return "steady"


def compute_ego_compensated_flow(
    flow: np.ndarray,
    grid_step: int = 16,
    ransac_thresh: float = 2.5,
    ignore_bottom_frac: float = 0.12,
    ignore_top_frac: float = 0.0,
) -> EgoMotionEstimate:
    """
    Estimate multi-axis ego-motion from a dense optical flow field using RANSAC homography.

    Args:
        flow: (H, W, 2) array of (u, v) pixel displacements from frame t to t+1.
        grid_step: Subsampling stride for RANSAC point correspondences.
        ransac_thresh: Reprojection error threshold (pixels) for background inliers.
        ignore_bottom_frac: Fraction of bottom rows excluded (handles handlebar/visor/hood).
        ignore_top_frac: Fraction of top rows excluded (handles featureless sky/glare).
    """
    flow = np.asarray(flow, dtype=np.float32)
    h, w = flow.shape[:2]

    # Baseline 1: translation-only median subtraction
    med_u = float(np.median(flow[..., 0]))
    med_v = float(np.median(flow[..., 1]))
    median_res = flow.copy()
    median_res[..., 0] -= med_u
    median_res[..., 1] -= med_v

    # Sample regular grid excluding visor/bottom strip (and optional sky strip)
    y_start = int(h * ignore_top_frac)
    y_end = int(h * (1.0 - ignore_bottom_frac))
    ys = np.arange(y_start + grid_step // 2, y_end, grid_step, dtype=np.float32)
    xs = np.arange(grid_step // 2, w, grid_step, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    pts1 = np.stack([gx.ravel(), gy.ravel()], axis=1)
    dx = flow[gy.astype(np.int32), gx.astype(np.int32), 0].ravel()
    dy = flow[gy.astype(np.int32), gx.astype(np.int32), 1].ravel()
    valid = np.isfinite(dx) & np.isfinite(dy)
    pts1 = pts1[valid]
    pts2 = pts1 + np.stack([dx[valid], dy[valid]], axis=1)

    H = np.eye(3, dtype=np.float64)
    inlier_ratio = 0.0
    if len(pts1) >= 16:
        H_est, mask = cv2.findHomography(
            pts1,
            pts2,
            method=cv2.RANSAC,
            ransacReprojThreshold=ransac_thresh,
            maxIters=1000,
            confidence=0.99,
        )
        if H_est is not None and mask is not None and np.all(np.isfinite(H_est)):
            H = H_est
            inlier_ratio = float(mask.mean())

    # Evaluate analytical ego-flow on full pixel grid
    full_y, full_x = np.mgrid[0:h, 0:w].astype(np.float32)
    denom = H[2, 0] * full_x + H[2, 1] * full_y + H[2, 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    pred_x = (H[0, 0] * full_x + H[0, 1] * full_y + H[0, 2]) / denom
    pred_y = (H[1, 0] * full_x + H[1, 1] * full_y + H[1, 2]) / denom
    ego_flow = np.stack([pred_x - full_x, pred_y - full_y], axis=-1).astype(np.float32)

    residual_flow = flow - ego_flow

    # Interpretable camera motion decomposition around image center
    cx, cy = w * 0.5, h * 0.5
    c_denom = H[2, 0] * cx + H[2, 1] * cy + H[2, 2]
    c_denom = c_denom if abs(c_denom) > 1e-6 else 1e-6
    pan_px = float((H[0, 0] * cx + H[0, 1] * cy + H[0, 2]) / c_denom - cx)
    tilt_px = float((H[1, 0] * cx + H[1, 1] * cy + H[1, 2]) / c_denom - cy)
    roll_deg = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
    scale = float(np.sqrt(H[0, 0] ** 2 + H[1, 0] ** 2))

    raw_med = float(np.median(np.hypot(flow[..., 0], flow[..., 1])))
    med_res_med = float(np.median(np.hypot(median_res[..., 0], median_res[..., 1])))
    hom_res_med = float(np.median(np.hypot(residual_flow[..., 0], residual_flow[..., 1])))

    flag = classify_disturbance(pan_px, tilt_px, roll_deg, inlier_ratio)

    return EgoMotionEstimate(
        homography=H,
        ego_flow=ego_flow,
        residual_flow=residual_flow,
        median_residual_flow=median_res,
        pan_px=pan_px,
        tilt_px=tilt_px,
        roll_deg=roll_deg,
        scale=scale,
        inlier_ratio=inlier_ratio,
        raw_median_mag=raw_med,
        median_res_median_mag=med_res_med,
        homography_res_median_mag=hom_res_med,
        disturbance_flag=flag,
    )


def flow_to_rgb(flow: np.ndarray, max_mag: float = 15.0) -> np.ndarray:
    """Convert (H, W, 2) optical flow into a fixed-scale HSV-to-RGB image for fair visual comparison."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((mag / max(max_mag, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def compute_hazard_sectors(
    residual_flow: np.ndarray,
    num_azimuth: int = 5,
    num_depth: int = 2,
    y_start_frac: float = 0.25,
    y_end_frac: float = 0.90,
    mag_scale: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate class-agnostic residual flow into a coarse forward egocentric sector grid.

    Returns:
        energy: (num_depth, num_azimuth) normalized 90th-percentile residual magnitude in [0, 1].
        mean_vec: (num_depth, num_azimuth, 2) median (u, v) residual vector per sector.
    """
    h, w = residual_flow.shape[:2]
    y0, y1 = int(h * y_start_frac), int(h * y_end_frac)
    roi = residual_flow[y0:y1, :, :]
    rh, rw = roi.shape[:2]

    energy = np.zeros((num_depth, num_azimuth), dtype=np.float32)
    mean_vec = np.zeros((num_depth, num_azimuth, 2), dtype=np.float32)

    for di in range(num_depth):
        ry0 = int(di * rh / num_depth)
        ry1 = int((di + 1) * rh / num_depth)
        for ai in range(num_azimuth):
            rx0 = int(ai * rw / num_azimuth)
            rx1 = int((ai + 1) * rw / num_azimuth)
            cell = roi[ry0:ry1, rx0:rx1, :]
            mag = np.hypot(cell[..., 0], cell[..., 1])
            energy[di, ai] = float(np.clip(np.percentile(mag, 90) / mag_scale, 0.0, 1.0))
            mean_vec[di, ai, 0] = float(np.median(cell[..., 0]))
            mean_vec[di, ai, 1] = float(np.median(cell[..., 1]))

    return energy, mean_vec
