"""
Temporal 360-degree approximate surround memory and calm 3-tier warning engine
for single helmet-camera rider assistance.

Pure Python + NumPy (no torch/ultralytics/OpenCV imports) so unit tests run instantly.

Design goals (SOTIF-friendly for Indian mixed traffic):
  1. `SurroundMemory360`: keeps recently seen actors alive as fading ghosts for
     `max_age_s` (~3.2 s) after they leave the forward camera cone — drifting passed
     actors slightly behind the bike while riding and rotating the memory frame by
     estimated head-yaw during shoulder checks.
  2. `WarningEngine`: prevents siren fatigue via 3-tier escalation (`0` ambient,
     `1` silent amber heads-up, `2` active red warning) with multi-frame hysteresis,
     per-track cooldown, bump suppression, and stopped-congestion suppression.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def actor_sector(lat_m: float, center_half_w_m: float = 2.0) -> str:
    """Assign a horizontal rider-relative direction sector (`LEFT`, `CENTER`, `RIGHT`)."""
    if lat_m < -center_half_w_m:
        return "LEFT"
    if lat_m > center_half_w_m:
        return "RIGHT"
    return "CENTER"


@dataclass
class WarningState:
    tier: int = 0  # 0 = ambient, 1 = heads-up, 2 = active alert
    sector: str = "NONE"  # LEFT | CENTER | RIGHT | NONE
    message: str = ""
    trigger_track_id: Optional[int] = None
    active_sectors: Dict[str, int] = field(
        default_factory=lambda: {"LEFT": 0, "CENTER": 0, "RIGHT": 0}
    )


class WarningEngine:
    """Calm 3-tier escalating warning engine with hysteresis and per-track cooldown."""

    def __init__(
        self,
        persist_frames: int = 3,
        cooldown_s: float = 2.5,
        headsup_dist_m: float = 14.0,
        alert_dist_m: float = 9.0,
        alert_corridor_m: float = 2.2,
        sector_cooldown_s: float = 1.5,
    ):
        self.persist_frames = max(1, int(persist_frames))
        self.cooldown_s = float(cooldown_s)
        self.headsup_dist_m = float(headsup_dist_m)
        self.alert_dist_m = float(alert_dist_m)
        self.alert_corridor_m = float(alert_corridor_m)
        self.sector_cooldown_s = float(sector_cooldown_s)
        self._streak: Dict[int, int] = {}
        self._last_alert_t: Dict[int, float] = {}
        self._last_sector_alert_t: Dict[str, float] = {}

    def reset(self) -> None:
        self._streak.clear()
        self._last_alert_t.clear()
        self._last_sector_alert_t.clear()

    def update(
        self,
        t_s: float,
        actors: Sequence[Dict],
        ego_regime: str = "steady_cruise",
        traffic_regime: str = "active_mixed_traffic",
    ) -> WarningState:
        """
        Evaluate live actors and return the current `WarningState`.

        Each actor dict should provide: `track_id`, `lat_m`, `fwd_m`, `motion_tag`.
        Optional: `area_growth_rate` (higher = closing faster).
        """
        sectors = {"LEFT": 0, "CENTER": 0, "RIGHT": 0}
        if traffic_regime == "stopped_congestion" or ego_regime == "stopped":
            self._streak.clear()
            return WarningState(active_sectors=sectors)

        seen_ids = set()
        best_tier = 0
        best_sector = "NONE"
        best_tid: Optional[int] = None
        best_score = -1.0

        for act in actors:
            tid = int(act.get("track_id", -1))
            if tid < 0 or act.get("is_memory", False):
                continue
            seen_ids.add(tid)
            tag = str(act.get("motion_tag", "stationary"))
            fwd_m = float(act.get("fwd_m", 99.0))
            lat_m = float(act.get("lat_m", 0.0))
            growth = float(act.get("area_growth_rate", 0.0))

            dynamic = tag in ("approaching", "crossing_in") and 0.0 <= fwd_m <= self.headsup_dist_m
            if dynamic:
                self._streak[tid] = self._streak.get(tid, 0) + 1
            else:
                self._streak[tid] = 0
                continue

            if self._streak[tid] < self.persist_frames:
                continue

            sec = actor_sector(lat_m)
            tier = 1
            # Escalate to Tier 2 only for fast-closing / converging actors inside corridor
            closing_fast = (tag == "approaching" and growth >= 0.45) or tag == "crossing_in"
            in_corridor = abs(lat_m) <= self.alert_corridor_m and 0.0 <= fwd_m <= self.alert_dist_m
            on_track_cd = (t_s - self._last_alert_t.get(tid, -1e9)) < self.cooldown_s
            on_sector_cd = (t_s - self._last_sector_alert_t.get(sec, -1e9)) < self.sector_cooldown_s
            if closing_fast and in_corridor and ego_regime != "bump_or_shock" and not (on_track_cd or on_sector_cd):
                tier = 2
                self._last_alert_t[tid] = float(t_s)
                self._last_sector_alert_t[sec] = float(t_s)

            if tier > sectors[sec]:
                sectors[sec] = tier

            score = tier * 100.0 + (self.headsup_dist_m - fwd_m)
            if score > best_score:
                best_score = score
                best_tier = tier
                best_sector = sec
                best_tid = tid

        # Clear streaks for disappeared tracks
        for tid in list(self._streak.keys()):
            if tid not in seen_ids:
                del self._streak[tid]

        if best_tier == 2:
            msg = f"ALERT: {best_sector}"
        elif best_tier == 1:
            msg = f"CHECK {best_sector}"
        else:
            msg = ""
        return WarningState(
            tier=best_tier,
            sector=best_sector,
            message=msg,
            trigger_track_id=best_tid,
            active_sectors=sectors,
        )


class SurroundMemory360:
    """
    Decaying approximate 360-degree object memory anchored around the ego motorcycle.

    - Live detections inside the forward camera cone are stored with `confidence=1.0`,
      `is_memory=False`.
    - When they disappear (passed beside the bike or after a head turn), they persist
      as decaying ghosts (`is_memory=True`), drifting backward by `ego_speed_mps` and
      rotating with estimated camera head-yaw.
    """

    def __init__(
        self,
        max_age_s: float = 3.2,
        deg_per_pan_px: float = 0.09,
        max_yaw_step_deg: float = 8.0,
        cruise_speed_mps: float = 4.2,
        min_fwd_m: float = -12.0,
        max_fwd_m: float = 32.0,
    ):
        self.max_age_s = float(max_age_s)
        self.deg_per_pan_px = float(deg_per_pan_px)
        self.max_yaw_step_deg = float(max_yaw_step_deg)
        self.cruise_speed_mps = float(cruise_speed_mps)
        self.min_fwd_m = float(min_fwd_m)
        self.max_fwd_m = float(max_fwd_m)
        self._items: Dict[int, Dict] = {}
        self._last_t_s: Optional[float] = None
        self._head_yaw_rad: float = 0.0

    def reset(self) -> None:
        self._items.clear()
        self._last_t_s = None
        self._head_yaw_rad = 0.0

    def update(
        self,
        t_s: float,
        live_actors: Sequence[Dict],
        pan_px: float = 0.0,
        ego_regime: str = "steady_cruise",
        img_w: int = 640,
    ) -> List[Dict]:
        dt = 0.0 if self._last_t_s is None else max(0.0, float(t_s) - self._last_t_s)
        self._last_t_s = float(t_s)

        # Rotate existing memory by head-pan delta so shoulder-checked actors persist off-axis.
        # Pan pixels are normalized against a 640 px reference frame so the effective
        # head-yaw per pixel is resolution-independent.
        eff_deg_per_px = self.deg_per_pan_px * (640.0 / max(float(img_w), 1.0))
        yaw_deg = float(np.clip(-pan_px * eff_deg_per_px, -self.max_yaw_step_deg, self.max_yaw_step_deg))
        rad = float(np.radians(yaw_deg))
        ca, sa = float(np.cos(rad)), float(np.sin(rad))

        # Cumulative head yaw (bounded to +/-65 deg); gently decays when cruising head-on.
        self._head_yaw_rad = float(np.clip(self._head_yaw_rad + rad, -np.radians(65.0), np.radians(65.0)))
        if ego_regime == "steady_cruise" and abs(pan_px) < 2.0:
            self._head_yaw_rad *= 0.85

        ego_speed = 0.0 if ego_regime == "stopped" else (self.cruise_speed_mps * 0.55 if ego_regime == "turning_or_weaving" else self.cruise_speed_mps)

        live_ids = set()
        for act in live_actors:
            tid = int(act["track_id"])
            live_ids.add(tid)
            self._items[tid] = {
                **act,
                "last_seen_t": float(t_s),
                "confidence": 1.0,
                "is_memory": False,
            }

        expired: List[int] = []
        for tid, item in self._items.items():
            if tid in live_ids:
                continue
            age = float(t_s) - item["last_seen_t"]
            if age > self.max_age_s:
                expired.append(tid)
                continue
            # Project ego travel along the motorcycle heading in the camera-aligned frame:
            # subtract the bike travel vector (-ds*sin(yaw), ds*cos(yaw)) from (lat, fwd).
            ds = ego_speed * dt
            lat = float(item["lat_m"]) + ds * float(np.sin(self._head_yaw_rad))
            fwd = float(item["fwd_m"]) - ds * float(np.cos(self._head_yaw_rad))
            # Rotate (lat, fwd) in ego horizontal plane
            r_lat = ca * lat - sa * fwd
            r_fwd = sa * lat + ca * fwd
            if not (self.min_fwd_m <= r_fwd <= self.max_fwd_m):
                expired.append(tid)
                continue
            item["lat_m"] = r_lat
            item["fwd_m"] = r_fwd
            item["confidence"] = float(np.clip(1.0 - age / self.max_age_s, 0.0, 1.0))
            item["is_memory"] = True
            item["trail_bev"] = None
            item["proj_bev"] = None

        for tid in expired:
            del self._items[tid]

        return list(self._items.values())


def filter_rider_focus(
    actors: Sequence[Dict],
    max_fwd_m: float = 15.0,
    min_fwd_m: float = -6.0,
    max_lat_m: float = 7.5,
    max_live: int = 6,
    max_ghosts: int = 5,
    min_ghost_conf: float = 0.25,
) -> List[Dict]:
    """
    Mimic how a real rider filters chaotic traffic down to a small actionable bubble:
      - Drops far-away / wide off-axis actors outside `[min_fwd_m, max_fwd_m] x [-max_lat_m, max_lat_m]`
      - Keeps only top-`max_live` live actors (prioritizing `approaching`/`crossing_in`, then nearest)
      - Keeps only top-`max_ghosts` freshest/nearest memory ghosts above `min_ghost_conf`
    """
    live = []
    ghosts = []
    for a in actors:
        fwd = float(a.get("fwd_m", 99.0))
        lat = float(a.get("lat_m", 99.0))
        if not (min_fwd_m <= fwd <= max_fwd_m and abs(lat) <= max_lat_m):
            continue
        if a.get("is_memory", False):
            if float(a.get("confidence", 0.0)) >= min_ghost_conf:
                ghosts.append(a)
        else:
            live.append(a)

    # Prioritize dynamic closing/crossing actors, then closest Euclidean distance
    live.sort(
        key=lambda a: (
            0 if a.get("motion_tag") in ("approaching", "crossing_in") else 1,
            float(np.hypot(float(a.get("lat_m", 0.0)), max(0.0, float(a.get("fwd_m", 0.0))))),
        )
    )
    # Prioritize highest-confidence (most recently seen), then closest ghosts
    ghosts.sort(
        key=lambda a: (
            -float(a.get("confidence", 0.0)),
            float(np.hypot(float(a.get("lat_m", 0.0)), float(a.get("fwd_m", 0.0)))),
        )
    )
    return live[: max(0, int(max_live))] + ghosts[: max(0, int(max_ghosts))]
