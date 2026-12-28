"""
5x2 lane-free forward egocentric hazard sector representation for unstructured
Indian mixed traffic on helmet-mounted cameras.

Produces per-sector:
  - hazard_score in [0, 1] (normalized 90th-percentile residual motion energy)
  - motion_tag in {"none", "parallel", "crossing_in", "approaching_or_oncoming"}
  - confidence_multiplier (SOTIF-style down-weighting under shake/unreliable fit)

Uses both complementary geometric layers:
  - Epipolar Sampson error when moving forward / under 3D parallax
  - 8-DoF Homography residual vector for directional motion tags and pure head turns
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.features.ego_motion_comp import EgoMotionEstimate, compute_hazard_sectors

AZIMUTH_LABELS = ("far_left", "left", "center", "right", "far_right")
DEPTH_LABELS = ("mid", "near")

CONFIDENCE_BY_FLAG: Dict[str, float] = {
    "steady": 1.0,
    "head_turn": 0.75,
    "high_parallax": 0.75,
    "severe_shake_or_bump": 0.50,
    "unreliable_fit": 0.25,
}


@dataclass
class SectorHazardGrid:
    """Structured 5x2 dynamic hazard output for a single frame pair."""

    scores: np.ndarray  # (2, 5) float32 in [0, 1]
    effective_scores: np.ndarray  # (2, 5) float32 scaled by confidence_multiplier
    motion_tags: List[List[str]]  # (2, 5) strings
    disturbance_flag: str
    confidence_multiplier: float
    mode_used: str  # "epipolar" | "homography"

    def high_risk_sectors(self, thresh: float = 0.65) -> List[Dict]:
        out = []
        for di, d_name in enumerate(DEPTH_LABELS):
            for ai, a_name in enumerate(AZIMUTH_LABELS):
                sc = float(self.scores[di, ai])
                if sc >= thresh:
                    out.append(
                        {
                            "depth": d_name,
                            "azimuth": a_name,
                            "score": round(sc, 3),
                            "effective_score": round(float(self.effective_scores[di, ai]), 3),
                            "motion_tag": self.motion_tags[di][ai],
                        }
                    )
        return out


def classify_sector_motion(
    u: float,
    v: float,
    azimuth_idx: int,
    num_azimuth: int = 5,
    min_mag: float = 1.5,
    approach_v_thresh: float = 2.0,
    cross_u_thresh: float = 1.5,
) -> str:
    """
    Classify coarse egocentric motion direction from a sector's median residual flow (u, v).
    """
    mag = float(np.hypot(u, v))
    if mag < min_mag:
        return "none"

    center_idx = (num_azimuth - 1) * 0.5
    # In image coords, +v points downward (closer / approaching ego), +u points right.
    if v >= approach_v_thresh and abs(v) >= abs(u):
        return "approaching_or_oncoming"
    if azimuth_idx < center_idx and u >= cross_u_thresh:
        return "crossing_in"
    if azimuth_idx > center_idx and u <= -cross_u_thresh:
        return "crossing_in"
    return "parallel"


def build_sector_hazard_grid(
    est: EgoMotionEstimate,
    num_azimuth: int = 5,
    num_depth: int = 2,
    y_start_frac: float = 0.25,
    y_end_frac: float = 0.82,
    epi_mag_scale: float = 8.0,
    hom_mag_scale: float = 12.0,
) -> SectorHazardGrid:
    """
    Fuse homography and epipolar residuals into a 5x2 lane-free hazard grid.

    Mode selection:
      - During `head_turn` with solid homography fit (`inlier_ratio >= 0.5`), use the
        8-DoF homography residual (avoids epipolar pure-rotation degeneracy).
      - Otherwise use the parallax-invariant epipolar Sampson residual for energy scoring.
    Motion tags always come from the directional homography residual vectors.
    """
    use_hom_energy = est.disturbance_flag == "head_turn" and est.inlier_ratio >= 0.50
    if use_hom_energy:
        scores, _ = compute_hazard_sectors(
            est.residual_flow,
            num_azimuth=num_azimuth,
            num_depth=num_depth,
            y_start_frac=y_start_frac,
            y_end_frac=y_end_frac,
            mag_scale=hom_mag_scale,
        )
        mode_used = "homography"
    else:
        scores, _ = compute_hazard_sectors(
            est.epipolar_residual,
            num_azimuth=num_azimuth,
            num_depth=num_depth,
            y_start_frac=y_start_frac,
            y_end_frac=y_end_frac,
            mag_scale=epi_mag_scale,
        )
        mode_used = "epipolar"

    _, hom_vecs = compute_hazard_sectors(
        est.residual_flow,
        num_azimuth=num_azimuth,
        num_depth=num_depth,
        y_start_frac=y_start_frac,
        y_end_frac=y_end_frac,
        mag_scale=hom_mag_scale,
    )

    motion_tags: List[List[str]] = []
    for di in range(num_depth):
        row_tags = []
        for ai in range(num_azimuth):
            u, v = float(hom_vecs[di, ai, 0]), float(hom_vecs[di, ai, 1])
            row_tags.append(classify_sector_motion(u, v, ai, num_azimuth=num_azimuth))
        motion_tags.append(row_tags)

    conf = float(CONFIDENCE_BY_FLAG.get(est.disturbance_flag, 0.5))
    return SectorHazardGrid(
        scores=scores,
        effective_scores=(scores * conf).astype(np.float32),
        motion_tags=motion_tags,
        disturbance_flag=est.disturbance_flag,
        confidence_multiplier=conf,
        mode_used=mode_used,
    )


def boxes_to_sector_mask(
    boxes_xyxy: np.ndarray,
    img_h: int,
    img_w: int,
    num_azimuth: int = 5,
    num_depth: int = 2,
    y_start_frac: float = 0.25,
    y_end_frac: float = 0.82,
) -> np.ndarray:
    """Map (N, 4) xyxy boxes to a boolean (num_depth, num_azimuth) sector occupancy grid."""
    occ = np.zeros((num_depth, num_azimuth), dtype=bool)
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return occ

    y0, y1 = img_h * y_start_frac, img_h * y_end_frac
    rh = max(y1 - y0, 1.0)
    rw = max(float(img_w), 1.0)

    for x1, y_top, x2, y_bot in boxes_xyxy:
        # Use box bottom-center (ground contact proxy) clipped to ROI when box overlaps ROI
        if y_bot < y0 or y_top > y1:
            continue
        cx = 0.5 * (float(x1) + float(x2))
        cy = min(max(float(y_bot), y0), y1 - 1e-3)
        ai = int(np.clip(cx / rw * num_azimuth, 0, num_azimuth - 1))
        di = int(np.clip((cy - y0) / rh * num_depth, 0, num_depth - 1))
        occ[di, ai] = True
    return occ
