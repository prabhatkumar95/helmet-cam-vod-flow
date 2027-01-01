"""
Long-term temporal traffic-movement understanding primitives for helmet-cam video.

Provides interpretable, stateful building blocks operating over 1-5 second windows
(rather than single 67 ms frame pairs):
  1. `RollingEgoState`: distinguishes momentary bumps from sustained head checks,
     stopped/crawling traffic, turning, and steady cruising.
  2. `TrackHistory` + `classify_track_trend`: estimates smoothed velocity, relative
     closing rate (box-area log-growth), motion tag, and future projected position.
  3. `build_trajectory_attention_map`: builds a smooth full-frame focus-direction
     distribution weighted toward *approaching* and *crossing* actors' projected paths.
  4. `EMAAttentionSmoother`: temporal exponential moving average reducing frame jitter.
  5. `classify_traffic_regime`: scene-level traffic state summary.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from src.evaluation.direction_metrics import normalize_distribution

TRAFFIC_ROAD_CLASSES = {0, 1, 2, 3, 5, 7}  # person, bicycle, car, motorcycle, bus, truck


@dataclass
class EgoSnapshot:
    pan_px: float
    tilt_px: float
    roll_deg: float
    raw_mag: float
    tilt_jerk_px: float = 0.0
    inlier_ratio: float = 1.0


class RollingEgoState:
    """Sliding-window estimator for multi-second rider/camera ego behavior."""

    def __init__(self, window_size: int = 15):
        self.window_size = max(3, int(window_size))
        self.history: Deque[EgoSnapshot] = deque(maxlen=self.window_size)
        self._prev_tilt: Optional[float] = None

    def update(
        self,
        pan_px: float,
        tilt_px: float,
        roll_deg: float,
        raw_mag: float,
        inlier_ratio: float = 1.0,
    ) -> str:
        jerk = abs(tilt_px - self._prev_tilt) if self._prev_tilt is not None else 0.0
        self._prev_tilt = tilt_px
        self.history.append(
            EgoSnapshot(
                pan_px=float(pan_px),
                tilt_px=float(tilt_px),
                roll_deg=float(roll_deg),
                raw_mag=float(raw_mag),
                tilt_jerk_px=float(jerk),
                inlier_ratio=float(inlier_ratio),
            )
        )
        return self.regime()

    def regime(self) -> str:
        if not self.history:
            return "steady_cruise"
        latest = self.history[-1]
        pans = [s.pan_px for s in self.history]
        rolls = [abs(s.roll_deg) for s in self.history]
        raws = [s.raw_mag for s in self.history]

        mean_raw = float(np.mean(raws))
        if mean_raw < 1.0:
            return "stopped"
        if latest.tilt_jerk_px >= 12.0 or abs(latest.roll_deg) >= 3.0:
            return "bump_or_shock"
        # Sustained head check: >=4 recent frames with consistent large horizontal pan
        recent = list(self.history)[-6:]
        high_pan = [s.pan_px for s in recent if abs(s.pan_px) >= 10.0]
        if len(high_pan) >= 4 and abs(float(np.mean(high_pan))) >= 10.0:
            return "sustained_head_check"
        if abs(float(np.mean(pans))) >= 5.0 or float(np.mean(rolls)) >= 1.5:
            return "turning_or_weaving"
        return "steady_cruise"


@dataclass
class TrackState:
    track_id: int
    cls_name: str
    cx: float
    cy: float
    vx: float  # px / sec
    vy: float  # px / sec
    area_growth_rate: float  # d(log area) / sec
    speed_px_s: float
    motion_tag: str  # stationary | approaching | receding | crossing_in | parallel
    salience: float  # relative weight for focus-direction map
    proj_x: float  # projected position after horizon_s
    proj_y: float


class TrackBuffer:
    """Stores per-track (time_s, cx, cy, area, cls_name) history over a rolling horizon."""

    def __init__(self, max_age_s: float = 3.0):
        self.max_age_s = float(max_age_s)
        self.tracks: Dict[int, List[Tuple[float, float, float, float, str]]] = {}

    def update(self, track_id: int, t_s: float, xyxy: Tuple[float, float, float, float], cls_name: str) -> None:
        x1, y1, x2, y2 = xyxy
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        area = max(1.0, (x2 - x1) * (y2 - y1))
        hist = self.tracks.setdefault(int(track_id), [])
        hist.append((float(t_s), float(cx), float(cy), float(area), str(cls_name)))
        self.prune(t_s)

    def prune(self, current_t_s: float) -> None:
        cutoff = current_t_s - self.max_age_s
        dead = []
        for tid, hist in self.tracks.items():
            trimmed = [item for item in hist if item[0] >= cutoff]
            if trimmed:
                self.tracks[tid] = trimmed
            else:
                dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

    def trail_xy(self, track_id: int) -> List[Tuple[float, float]]:
        return [(item[1], item[2]) for item in self.tracks.get(int(track_id), [])]

    def apply_ego_shift(self, dx: float, dy: float) -> None:
        """Shift all stored historical positions by (dx, dy) from prev -> curr image frame."""
        dx_f, dy_f = float(dx), float(dy)
        if not (np.isfinite(dx_f) and np.isfinite(dy_f)):
            return
        for tid, hist in self.tracks.items():
            self.tracks[tid] = [(t, cx + dx_f, cy + dy_f, area, cname) for (t, cx, cy, area, cname) in hist]

    def apply_ego_homography(self, H: np.ndarray) -> None:
        """
        Warp all stored historical positions from prev -> curr image coordinates using a
        3x3 RANSAC homography H so camera pan/tilt/roll is removed from track trails and velocity.
        """
        H_arr = np.asarray(H, dtype=np.float64)
        if H_arr.shape != (3, 3) or not np.all(np.isfinite(H_arr)):
            return
        # Local scale factor of the homography's 2x2 part: under a zoom-like warp the
        # projected box area scales by ~det_2x2 / denom^2, so compensate stored areas
        # to keep area-growth (approach) estimates free of ego-zoom artifacts.
        det_2x2 = abs(H_arr[0, 0] * H_arr[1, 1] - H_arr[0, 1] * H_arr[1, 0])
        for tid, hist in self.tracks.items():
            warped = []
            for t, cx, cy, area, cname in hist:
                denom = H_arr[2, 0] * cx + H_arr[2, 1] * cy + H_arr[2, 2]
                if abs(denom) <= 1e-6:
                    warped.append((t, cx, cy, area, cname))
                    continue
                nx = (H_arr[0, 0] * cx + H_arr[0, 1] * cy + H_arr[0, 2]) / denom
                ny = (H_arr[1, 0] * cx + H_arr[1, 1] * cy + H_arr[1, 2]) / denom
                if np.isfinite(nx) and np.isfinite(ny):
                    det_scale = float(np.clip(det_2x2 / max(denom * denom, 1e-6), 0.75, 1.35))
                    warped.append((t, float(nx), float(ny), max(1.0, float(area * det_scale)), cname))
                else:
                    warped.append((t, cx, cy, area, cname))
            self.tracks[tid] = warped


def classify_track_trend(
    track_id: int,
    history: List[Tuple[float, float, float, float, str]],
    img_w: int,
    img_h: int,
    horizon_s: float = 0.7,
    stationary_speed_px_s: float = 18.0,
    approach_growth_thresh: float = 0.35,
    cross_vx_thresh: float = 28.0,
) -> TrackState:
    """Estimate smoothed trajectory velocity, closing trend, and projected position."""
    t_now, cx, cy, area_now, cls_name = history[-1]
    if len(history) < 2:
        return TrackState(
            track_id=track_id,
            cls_name=cls_name,
            cx=cx,
            cy=cy,
            vx=0.0,
            vy=0.0,
            area_growth_rate=0.0,
            speed_px_s=0.0,
            motion_tag="stationary",
            salience=0.25,
            proj_x=cx,
            proj_y=cy,
        )

    # Compare against the oldest entry within the recent ~1.2 s window for stability
    ref = history[0]
    for item in history:
        if t_now - item[0] <= 1.2:
            ref = item
            break
    dt = max(t_now - ref[0], 1e-3)
    vx = (cx - ref[1]) / dt
    vy = (cy - ref[2]) / dt
    speed = float(np.hypot(vx, vy))

    # Outlier-resistant box-area trend: instead of a raw two-point endpoint log-growth
    # (a single detection merge/jump would fake an "approaching" spike), take the median
    # of consecutive per-step log-growth rates over the recent ~1.2 s window.
    win = [it for it in history if t_now - it[0] <= 1.2]
    if len(win) < 2:
        win = history[-2:]
    if len(win) == 2:
        raw_rate = (np.log(max(win[1][3], 1.0)) - np.log(max(win[0][3], 1.0))) / max(
            win[1][0] - win[0][0], 1e-3
        )
        area_growth = float(np.clip(raw_rate, -0.30, 0.30))
    else:
        step_rates = []
        for a, b in zip(win[:-1], win[1:]):
            step_dt = b[0] - a[0]
            if step_dt > 1e-4:
                step_rates.append((np.log(max(b[3], 1.0)) - np.log(max(a[3], 1.0))) / step_dt)
        area_growth = float(np.median(step_rates)) if step_rates else 0.0

    center_x = 0.5 * img_w
    moving_inward = (cx < center_x and vx >= cross_vx_thresh) or (cx > center_x and vx <= -cross_vx_thresh)

    if area_growth >= approach_growth_thresh:
        motion_tag = "approaching"
        salience = 1.0 + min(area_growth, 2.0)
    elif moving_inward:
        motion_tag = "crossing_in"
        salience = 1.2 + min(abs(vx) / 120.0, 1.0)
    elif area_growth <= -approach_growth_thresh:
        motion_tag = "receding"
        salience = 0.25
    elif speed < stationary_speed_px_s:
        motion_tag = "stationary"
        salience = 0.30
    else:
        motion_tag = "parallel"
        salience = 0.65

    proj_x = float(np.clip(cx + horizon_s * vx, 0.0, img_w - 1.0))
    proj_y = float(np.clip(cy + horizon_s * vy, 0.0, img_h - 1.0))

    return TrackState(
        track_id=track_id,
        cls_name=cls_name,
        cx=cx,
        cy=cy,
        vx=float(vx),
        vy=float(vy),
        area_growth_rate=area_growth,
        speed_px_s=speed,
        motion_tag=motion_tag,
        salience=float(salience),
        proj_x=proj_x,
        proj_y=proj_y,
    )


def build_trajectory_attention_map(
    h: int,
    w: int,
    track_states: List[TrackState],
    sigma_frac: float = 0.09,
    center_prior_weight: float = 0.12,
) -> np.ndarray:
    """
    Build a smooth full-frame focus-direction probability map placed at each actor's
    *projected* future position, weighted by dynamic trend salience.
    """
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = max(w * sigma_frac, 1.0)
    sy = max(h * sigma_frac, 1.0)

    # Weak forward-center prior keeps distribution well-defined when no actors are tracked
    cx0, cy0 = (w - 1) * 0.5, (h - 1) * 0.5
    acc = center_prior_weight * np.exp(
        -0.5 * (((x - cx0) / (w * 0.22)) ** 2 + ((y - cy0) / (h * 0.22)) ** 2)
    ).astype(np.float32)

    for st in track_states:
        g = np.exp(-0.5 * (((x - st.proj_x) / sx) ** 2 + ((y - st.proj_y) / sy) ** 2)).astype(np.float32)
        acc += float(st.salience) * g

    return normalize_distribution(acc)


class EMAAttentionSmoother:
    """Temporal exponential moving average smoother for focus-direction distributions."""

    def __init__(self, alpha: float = 0.35):
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self._state: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._state = None

    def update(self, heatmap: np.ndarray) -> np.ndarray:
        cur = normalize_distribution(heatmap)
        if self._state is None or self._state.shape != cur.shape:
            self._state = cur
        else:
            self._state = normalize_distribution(self.alpha * cur + (1.0 - self.alpha) * self._state)
        return self._state


def classify_traffic_regime(
    n_actors: int,
    n_dynamic: int,
    ego_regime: str,
) -> str:
    """Coarse scene-level traffic state from actor counts and rolling ego behavior."""
    if ego_regime == "stopped" and n_actors >= 4:
        return "stopped_congestion"
    if n_actors >= 8 and n_dynamic <= max(2, n_actors // 4):
        return "dense_crawl"
    if n_dynamic >= 3 or n_actors >= 6:
        return "active_mixed_traffic"
    return "light_flowing"
