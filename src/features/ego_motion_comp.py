"""
Multi-axis ego-motion compensation utilities for helmet-mounted camera footage.

Compares three complementary layers for isolating independently moving road users
in unstructured Indian traffic under multi-axis helmet motion:
  1. 2-DoF median subtraction (pure translation / pan baseline)
  2. 8-DoF RANSAC homography residual (handles pure 3D rotation: yaw, pitch, roll + planar ground)
  3. Epipolar / Fundamental-matrix Sampson residual (handles 3D forward-translation parallax!)

Also includes an ego-bike self-mask for ignoring the rider's own handlebar/mirror/headlight
and a rule-based SOTIF-style camera disturbance flag.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class EgoMotionEstimate:
    """Estimated frame-to-frame camera motion and diagnostic metrics."""

    homography: np.ndarray  # 3x3 mapping (x, y) at t -> (x', y') at t+1
    ego_flow: np.ndarray  # (H, W, 2) float32 predicted background flow
    residual_flow: np.ndarray  # (H, W, 2) float32 (flow - ego_flow)
    median_residual_flow: np.ndarray  # (H, W, 2) float32 translation-only baseline
    epipolar_residual: np.ndarray  # (H, W) float32 Sampson distance (pixels) violating rigid 3D scene
    epipolar_inlier_ratio: float  # Fundamental-matrix background-consensus ratio
    pan_px: float  # Horizontal shift at image center (yaw/pan proxy)
    tilt_px: float  # Vertical shift at image center (pitch/bump proxy)
    roll_deg: float  # In-plane rotation angle (lean/roll proxy)
    scale: float  # Radial zoom factor (>1 approaching / forward motion)
    inlier_ratio: float  # RANSAC homography background-consensus ratio
    raw_median_mag: float
    median_res_median_mag: float
    homography_res_median_mag: float
    epipolar_median_err: float
    disturbance_flag: str  # steady | head_turn | severe_shake_or_bump | high_parallax | unreliable_fit
    tilt_jerk_px: Optional[float] = None  # |tilt_t - tilt_{t-1}| when sequential prev_tilt_px is supplied

    def to_dict(self) -> Dict:
        out = {
            "pan_px": round(self.pan_px, 2),
            "tilt_px": round(self.tilt_px, 2),
            "roll_deg": round(self.roll_deg, 2),
            "scale": round(self.scale, 4),
            "inlier_ratio": round(self.inlier_ratio, 3),
            "epipolar_inlier_ratio": round(self.epipolar_inlier_ratio, 3),
            "raw_median_mag": round(self.raw_median_mag, 2),
            "median_res_median_mag": round(self.median_res_median_mag, 2),
            "homography_res_median_mag": round(self.homography_res_median_mag, 2),
            "epipolar_median_err": round(self.epipolar_median_err, 2),
            "disturbance_flag": self.disturbance_flag,
        }
        if self.tilt_jerk_px is not None:
            out["tilt_jerk_px"] = round(self.tilt_jerk_px, 2)
        return out


def make_ego_mask(h: int, w: int, bottom_frac: float = 0.12) -> np.ndarray:
    """Boolean mask (True = valid scene, False = masked ego-bike/handlebar strip at bottom)."""
    mask = np.ones((h, w), dtype=bool)
    if bottom_frac > 0:
        mask[int(h * (1.0 - bottom_frac)) :, :] = False
    return mask


def classify_disturbance(
    pan_px: float,
    tilt_px: float,
    roll_deg: float,
    inlier_ratio: float,
    epipolar_inlier_ratio: float,
    pan_thresh: float = 12.0,
    tilt_thresh: float = 10.0,
    roll_thresh: float = 2.0,
    min_inlier_ratio: float = 0.35,
    prev_tilt_px: Optional[float] = None,
    tilt_jerk_thresh: float = 12.0,
) -> str:
    """
    Simple, interpretable rule-based camera disturbance flag (SOTIF-style proxy).

    When `prev_tilt_px` is supplied (sequential video mode), bumps/shake are detected
    via temporal pitch jerk `|tilt_t - tilt_{t-1}| >= tilt_jerk_thresh` instead of raw
    `abs(tilt_px)`, avoiding false alarms caused by a steady downward helmet-cam mount angle.
    """
    if epipolar_inlier_ratio < min_inlier_ratio and inlier_ratio < min_inlier_ratio:
        return "unreliable_fit"
    is_pitch_shock = (
        abs(tilt_px - prev_tilt_px) >= tilt_jerk_thresh
        if prev_tilt_px is not None
        else abs(tilt_px) >= tilt_thresh
    )
    if is_pitch_shock or abs(roll_deg) >= roll_thresh:
        return "severe_shake_or_bump"
    if abs(pan_px) >= pan_thresh:
        return "head_turn"
    if inlier_ratio < min_inlier_ratio and epipolar_inlier_ratio >= 0.55:
        return "high_parallax"
    return "steady"


def compute_sampson_error_field(
    flow: np.ndarray, F: np.ndarray
) -> np.ndarray:
    """
    Vectorized Sampson distance (in pixels) for every pixel (x, y) -> (x+u, y+v)
    against fundamental matrix F. Static 3D points (regardless of depth!) have
    low Sampson error; independently moving objects violate the epipolar constraint.
    """
    h, w = flow.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x2 = x + flow[..., 0]
    y2 = y + flow[..., 1]

    F = F.astype(np.float32)
    # Fx1
    fx0 = F[0, 0] * x + F[0, 1] * y + F[0, 2]
    fx1 = F[1, 0] * x + F[1, 1] * y + F[1, 2]
    fx2 = F[2, 0] * x + F[2, 1] * y + F[2, 2]

    # F^T x2
    ftx0 = F[0, 0] * x2 + F[1, 0] * y2 + F[2, 0]
    ftx1 = F[0, 1] * x2 + F[1, 1] * y2 + F[2, 1]

    # x2^T F x1
    num = x2 * fx0 + y2 * fx1 + fx2
    denom = fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1
    denom = np.where(denom < 1e-6, 1e-6, denom)
    return (np.abs(num) / np.sqrt(denom)).astype(np.float32)


def compute_ego_compensated_flow(
    flow: np.ndarray,
    grid_step: int = 16,
    ransac_thresh: float = 2.5,
    epipolar_thresh: float = 1.5,
    ignore_bottom_frac: float = 0.12,
    ignore_top_frac: float = 0.0,
    prev_tilt_px: Optional[float] = None,
    tilt_jerk_thresh: float = 12.0,
) -> EgoMotionEstimate:
    """
    Estimate multi-axis ego-motion from a dense optical flow field using both
    RANSAC homography (rotation/planar) and RANSAC fundamental matrix (3D parallax).
    """
    flow = np.asarray(flow, dtype=np.float32)
    h, w = flow.shape[:2]
    ego_mask = make_ego_mask(h, w, bottom_frac=ignore_bottom_frac)

    # Baseline 1: translation-only median subtraction (over unmasked scene)
    med_u = float(np.median(flow[..., 0][ego_mask]))
    med_v = float(np.median(flow[..., 1][ego_mask]))
    median_res = flow.copy()
    median_res[..., 0] -= med_u
    median_res[..., 1] -= med_v

    # Sample regular grid excluding visor/handlebar bottom strip (and optional sky strip)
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
    epi_res = np.zeros((h, w), dtype=np.float32)
    epi_inlier_ratio = 0.0

    if len(pts1) >= 16:
        try:
            H_est, mask_h = cv2.findHomography(
                pts1,
                pts2,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thresh,
                maxIters=1000,
                confidence=0.99,
            )
            if H_est is not None and mask_h is not None and np.all(np.isfinite(H_est)):
                H = H_est
                inlier_ratio = float(mask_h.mean())
        except cv2.error:
            pass

        # Guard OpenCV 4.13 assertion in findFundamentalMat on degenerate/near-zero flow
        if float(np.std(dx[valid]) + np.std(dy[valid])) > 1e-3:
            try:
                F_est, mask_f = cv2.findFundamentalMat(
                    pts1,
                    pts2,
                    method=cv2.FM_RANSAC,
                    ransacReprojThreshold=epipolar_thresh,
                    confidence=0.99,
                    maxIters=1000,
                )
                if F_est is not None and F_est.shape == (3, 3) and mask_f is not None and np.all(np.isfinite(F_est)):
                    epi_inlier_ratio = float(mask_f.mean())
                    epi_res = compute_sampson_error_field(flow, F_est)
            except cv2.error:
                pass
        else:
            # Degenerate zero/pure-translation flow: all points already satisfy background consensus
            epi_inlier_ratio = 1.0

    # Zero out masked ego-bike bottom strip for visualization & sector scoring
    median_res[~ego_mask] = 0.0
    epi_res[~ego_mask] = 0.0

    # Evaluate analytical homography ego-flow on full pixel grid
    full_y, full_x = np.mgrid[0:h, 0:w].astype(np.float32)
    denom = H[2, 0] * full_x + H[2, 1] * full_y + H[2, 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    pred_x = (H[0, 0] * full_x + H[0, 1] * full_y + H[0, 2]) / denom
    pred_y = (H[1, 0] * full_x + H[1, 1] * full_y + H[1, 2]) / denom
    ego_flow = np.stack([pred_x - full_x, pred_y - full_y], axis=-1).astype(np.float32)

    residual_flow = flow - ego_flow
    residual_flow[~ego_mask] = 0.0

    # Interpretable camera motion decomposition around image center
    cx, cy = w * 0.5, h * 0.5
    c_denom = H[2, 0] * cx + H[2, 1] * cy + H[2, 2]
    c_denom = c_denom if abs(c_denom) > 1e-6 else 1e-6
    pan_px = float((H[0, 0] * cx + H[0, 1] * cy + H[0, 2]) / c_denom - cx)
    tilt_px = float((H[1, 0] * cx + H[1, 1] * cy + H[1, 2]) / c_denom - cy)
    roll_deg = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))
    scale = float(np.sqrt(H[0, 0] ** 2 + H[1, 0] ** 2))

    raw_med = float(np.median(np.hypot(flow[..., 0], flow[..., 1])[ego_mask]))
    med_res_med = float(np.median(np.hypot(median_res[..., 0], median_res[..., 1])[ego_mask]))
    hom_res_med = float(np.median(np.hypot(residual_flow[..., 0], residual_flow[..., 1])[ego_mask]))
    epi_med = float(np.median(epi_res[ego_mask]))

    tilt_jerk_px = abs(tilt_px - prev_tilt_px) if prev_tilt_px is not None else None
    flag = classify_disturbance(
        pan_px,
        tilt_px,
        roll_deg,
        inlier_ratio,
        epi_inlier_ratio,
        prev_tilt_px=prev_tilt_px,
        tilt_jerk_thresh=tilt_jerk_thresh,
    )

    return EgoMotionEstimate(
        homography=H,
        ego_flow=ego_flow,
        residual_flow=residual_flow,
        median_residual_flow=median_res,
        epipolar_residual=epi_res,
        epipolar_inlier_ratio=epi_inlier_ratio,
        pan_px=pan_px,
        tilt_px=tilt_px,
        roll_deg=roll_deg,
        scale=scale,
        inlier_ratio=inlier_ratio,
        raw_median_mag=raw_med,
        median_res_median_mag=med_res_med,
        homography_res_median_mag=hom_res_med,
        epipolar_median_err=epi_med,
        disturbance_flag=flag,
        tilt_jerk_px=tilt_jerk_px,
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
    residual_map: np.ndarray,
    num_azimuth: int = 5,
    num_depth: int = 2,
    y_start_frac: float = 0.25,
    y_end_frac: float = 0.88,
    mag_scale: float = 12.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Aggregate a class-agnostic residual map into a coarse forward egocentric sector grid.

    Accepts either:
      - (H, W, 2) vector residual flow -> returns (energy, median_vec)
      - (H, W) scalar residual map (e.g. Sampson epipolar error) -> returns (energy, None)
    """
    h, w = residual_map.shape[:2]
    y0, y1 = int(h * y_start_frac), int(h * y_end_frac)
    roi = residual_map[y0:y1]
    rh, rw = roi.shape[:2]
    is_vec = roi.ndim == 3 and roi.shape[-1] == 2

    energy = np.zeros((num_depth, num_azimuth), dtype=np.float32)
    mean_vec = np.zeros((num_depth, num_azimuth, 2), dtype=np.float32) if is_vec else None

    for di in range(num_depth):
        ry0 = int(di * rh / num_depth)
        ry1 = int((di + 1) * rh / num_depth)
        for ai in range(num_azimuth):
            rx0 = int(ai * rw / num_azimuth)
            rx1 = int((ai + 1) * rw / num_azimuth)
            cell = roi[ry0:ry1, rx0:rx1]
            mag = np.hypot(cell[..., 0], cell[..., 1]) if is_vec else np.abs(cell)
            energy[di, ai] = float(np.clip(np.percentile(mag, 90) / mag_scale, 0.0, 1.0))
            if is_vec:
                mean_vec[di, ai, 0] = float(np.median(cell[..., 0]))
                mean_vec[di, ai, 1] = float(np.median(cell[..., 1]))

    return energy, mean_vec
