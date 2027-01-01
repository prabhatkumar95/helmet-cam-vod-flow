"""Unit tests for features/surround_memory.py using Python stdlib unittest."""

import sys
import os
import math

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest

from src.features.surround_memory import (
    SurroundMemory360,
    WarningEngine,
    actor_sector,
    filter_rider_focus,
)


def _actor(
    track_id,
    lat_m,
    fwd_m,
    motion_tag="approaching",
    area_growth_rate=0.0,
    is_memory=False,
):
    """Build a minimal actor dict accepted by WarningEngine.update / SurroundMemory360.update."""
    return {
        "track_id": track_id,
        "lat_m": lat_m,
        "fwd_m": fwd_m,
        "motion_tag": motion_tag,
        "area_growth_rate": area_growth_rate,
        "is_memory": is_memory,
    }


class TestActorSector(unittest.TestCase):
    """Tests for actor_sector lateral direction binning."""

    def test_left_of_band_is_left(self):
        """Any lateral offset below -2.0 m maps to 'LEFT'."""
        self.assertEqual(actor_sector(-2.5), "LEFT")
        self.assertEqual(actor_sector(-10.0), "LEFT")

    def test_right_of_band_is_right(self):
        """Any lateral offset above +2.0 m maps to 'RIGHT'."""
        self.assertEqual(actor_sector(2.5), "RIGHT")
        self.assertEqual(actor_sector(12.0), "RIGHT")

    def test_within_band_is_center(self):
        """Lateral offsets inside the +/-2.0 m band map to 'CENTER'."""
        self.assertEqual(actor_sector(0.0), "CENTER")
        self.assertEqual(actor_sector(1.9), "CENTER")
        self.assertEqual(actor_sector(-1.9), "CENTER")

    def test_band_edges_are_center(self):
        """Exactly -2.0 / +2.0 sit on the boundary and stay 'CENTER'."""
        for lat in (-2.0, 0.0, 2.0):
            with self.subTest(lat_m=lat):
                self.assertEqual(actor_sector(lat), "CENTER")


class TestWarningEngine(unittest.TestCase):
    """Tests for WarningEngine hysteresis, escalation, cooldown and suppression."""

    def test_hysteresis_warns_only_after_persist_frames(self):
        """An approaching actor stays silent on frames 1-2 and warns tier 1 on frame 3."""
        engine = WarningEngine(persist_frames=3)
        actor = _actor(1, lat_m=0.5, fwd_m=10.0, motion_tag="approaching", area_growth_rate=0.1)

        s1 = engine.update(0.0, [actor])
        s2 = engine.update(0.5, [actor])
        s3 = engine.update(1.0, [actor])

        self.assertEqual(s1.tier, 0)
        self.assertEqual(s1.message, "")
        self.assertEqual(s2.tier, 0)
        self.assertEqual(s2.message, "")
        self.assertEqual(s3.tier, 1)
        self.assertEqual(s3.message, "CHECK CENTER")
        self.assertEqual(s3.trigger_track_id, 1)
        self.assertEqual(s3.active_sectors["CENTER"], 1)

    def test_fast_closing_actor_escalates_to_tier2(self):
        """area_growth_rate >= 0.45 inside the corridor escalates to 'ALERT: CENTER'."""
        engine = WarningEngine()
        actor = _actor(1, lat_m=1.0, fwd_m=6.0, motion_tag="approaching", area_growth_rate=0.5)

        state = None
        for t in (0.0, 0.5, 1.0):
            state = engine.update(t, [actor])

        self.assertEqual(state.tier, 2)
        self.assertEqual(state.sector, "CENTER")
        self.assertEqual(state.message, "ALERT: CENTER")
        self.assertEqual(state.trigger_track_id, 1)

    def test_crossing_in_inside_corridor_escalates_to_tier2(self):
        """A crossing_in actor inside the corridor is fast-closing even with zero growth rate."""
        engine = WarningEngine()
        actor = _actor(1, lat_m=1.5, fwd_m=7.0, motion_tag="crossing_in")

        state = None
        for t in (0.0, 0.5, 1.0):
            state = engine.update(t, [actor])

        self.assertEqual(state.tier, 2)
        self.assertEqual(state.message, "ALERT: CENTER")

    def test_cooldown_suppresses_repeat_tier2_for_same_track(self):
        """A second tier-2 escalation for the same track within cooldown_s degrades to tier 1."""
        engine = WarningEngine(persist_frames=3, cooldown_s=2.5)
        actor = _actor(1, lat_m=0.0, fwd_m=5.0, motion_tag="crossing_in")

        state = None
        for t in (0.0, 0.5, 1.0):
            state = engine.update(t, [actor])
        self.assertEqual(state.tier, 2)  # first alert fires at t=1.0

        # t=1.5 and t=3.0 are still within 2.5 s of the last alert -> suppressed to tier 1
        for t in (1.5, 3.0):
            state = engine.update(t, [actor])
            self.assertEqual(state.tier, 1)
            self.assertEqual(state.message, "CHECK CENTER")

        # Once the cooldown window lapses (t >= 3.5) the tier-2 alert can fire again
        state = engine.update(4.0, [actor])
        self.assertEqual(state.tier, 2)
        self.assertEqual(state.message, "ALERT: CENTER")

    def test_bump_regime_caps_warning_at_tier1(self):
        """ego_regime='bump_or_shock' blocks tier-2 escalation even for a fast-closing actor."""
        engine = WarningEngine()
        actor = _actor(1, lat_m=0.5, fwd_m=5.0, motion_tag="approaching", area_growth_rate=0.6)

        state = None
        for t in (0.0, 0.5, 1.0):
            state = engine.update(t, [actor], ego_regime="bump_or_shock")

        self.assertEqual(state.tier, 1)
        self.assertEqual(state.message, "CHECK CENTER")
        self.assertEqual(state.trigger_track_id, 1)

    def test_stopped_congestion_returns_tier0(self):
        """traffic_regime='stopped_congestion' suppresses every warning (tier 0, empty message)."""
        engine = WarningEngine()
        actor = _actor(1, lat_m=0.0, fwd_m=5.0, motion_tag="crossing_in")

        for t in (0.0, 0.5, 1.0):
            state = engine.update(t, [actor], traffic_regime="stopped_congestion")
            self.assertEqual(state.tier, 0)
            self.assertEqual(state.message, "")
            self.assertEqual(state.sector, "NONE")


class TestSurroundMemory360(unittest.TestCase):
    """Tests for SurroundMemory360 ghost-memory lifecycle."""

    def test_live_actor_is_fresh_non_memory(self):
        """A live detection is stored with is_memory=False and confidence=1.0."""
        mem = SurroundMemory360()
        items = mem.update(0.0, [_actor(1, 0.0, 10.0)])
        self.assertEqual(len(items), 1)
        self.assertFalse(items[0]["is_memory"])
        self.assertEqual(items[0]["confidence"], 1.0)
        self.assertEqual(items[0]["track_id"], 1)

    def test_disappeared_actor_becomes_fading_memory_drifting_back(self):
        """A vanished actor becomes a ghost with 0 < confidence < 1 that drifts backward while riding."""
        mem = SurroundMemory360(max_age_s=3.2, cruise_speed_mps=4.2)
        mem.update(0.0, [_actor(1, 0.0, 10.0)])

        # Actor disappears at t=0.5: ghost appears, faded, and already drifted backward
        ghost = mem.update(0.5, [])[0]
        self.assertTrue(ghost["is_memory"])
        self.assertGreater(ghost["confidence"], 0.0)
        self.assertLess(ghost["confidence"], 1.0)
        self.assertLess(ghost["fwd_m"], 10.0)

        # Keep riding: after 2.5 s total the ghost has passed behind the bike
        for t in (1.0, 1.5, 2.0, 2.5):
            ghost = mem.update(t, [])[0]
        self.assertLess(ghost["fwd_m"], 0.0)
        self.assertAlmostEqual(ghost["fwd_m"], 10.0 - 4.2 * 2.5, places=6)
        self.assertGreater(ghost["confidence"], 0.0)

    def test_expired_memory_is_dropped(self):
        """Once age > max_age_s the ghost is removed from memory entirely."""
        mem = SurroundMemory360(max_age_s=3.2)
        mem.update(0.0, [_actor(1, 0.0, 10.0)])

        # age = 3.1 s <= 3.2 s: still retained as a ghost
        items = mem.update(3.1, [])
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0]["is_memory"])

        # age = 3.3 s > 3.2 s: dropped
        items = mem.update(3.3, [])
        self.assertEqual(items, [])

    def test_pan_rotation_shifts_unobserved_actor_laterally(self):
        """During a shoulder check (pan_px != 0) unobserved ghosts rotate laterally; live actors do not."""
        mem = SurroundMemory360(deg_per_pan_px=0.09, max_yaw_step_deg=8.0)
        mem.update(0.0, [
            _actor(1, 0.0, 10.0),  # disappears -> becomes a ghost
            _actor(2, 0.0, 8.0),   # stays live -> must NOT rotate
        ])

        items = mem.update(0.5, [_actor(2, 0.0, 8.0)], pan_px=50.0, ego_regime="stopped")
        by_id = {item["track_id"]: item for item in items}

        # yaw = clip(-50 * 0.09, -8, 8) = -4.5 deg; (lat, fwd) = (0, 10) rotates to:
        yaw_rad = math.radians(-4.5)
        self.assertAlmostEqual(by_id[1]["lat_m"], -math.sin(yaw_rad) * 10.0, places=4)
        self.assertAlmostEqual(by_id[1]["fwd_m"], math.cos(yaw_rad) * 10.0, places=4)
        self.assertTrue(by_id[1]["is_memory"])

        # The live actor is re-stored unchanged on every step
        self.assertFalse(by_id[2]["is_memory"])
        self.assertAlmostEqual(by_id[2]["lat_m"], 0.0)
        self.assertAlmostEqual(by_id[2]["fwd_m"], 8.0)


class TestFilterRiderFocus(unittest.TestCase):
    """Tests for the range-gated top-K rider attention bubble filter."""

    def test_drops_far_and_wide_actors(self):
        actors = [
            {"track_id": 1, "lat_m": 0.0, "fwd_m": 8.0, "motion_tag": "parallel", "is_memory": False},
            {"track_id": 2, "lat_m": 0.0, "fwd_m": 22.0, "motion_tag": "approaching", "is_memory": False},
            {"track_id": 3, "lat_m": 10.0, "fwd_m": 6.0, "motion_tag": "approaching", "is_memory": False},
            {"track_id": 4, "lat_m": 0.0, "fwd_m": -9.0, "motion_tag": "stationary", "is_memory": True, "confidence": 0.9},
        ]
        out = filter_rider_focus(actors, max_fwd_m=15.0, min_fwd_m=-6.0, max_lat_m=7.5)
        self.assertEqual([a["track_id"] for a in out], [1])

    def test_prioritizes_dynamic_and_caps_live(self):
        actors = [
            {"track_id": 1, "lat_m": 0.0, "fwd_m": 3.0, "motion_tag": "stationary", "is_memory": False},
            {"track_id": 2, "lat_m": 0.0, "fwd_m": 12.0, "motion_tag": "approaching", "is_memory": False},
            {"track_id": 3, "lat_m": 0.0, "fwd_m": 9.0, "motion_tag": "crossing_in", "is_memory": False},
        ]
        out = filter_rider_focus(actors, max_live=2, max_ghosts=0)
        self.assertEqual([a["track_id"] for a in out], [3, 2])

    def test_caps_ghosts_by_confidence_and_drops_stale(self):
        actors = [
            {"track_id": 1, "lat_m": 0.0, "fwd_m": 4.0, "is_memory": True, "confidence": 0.10},
            {"track_id": 2, "lat_m": 0.0, "fwd_m": 5.0, "is_memory": True, "confidence": 0.90},
            {"track_id": 3, "lat_m": 0.0, "fwd_m": 3.0, "is_memory": True, "confidence": 0.60},
            {"track_id": 4, "lat_m": 0.0, "fwd_m": 2.0, "is_memory": True, "confidence": 0.40},
        ]
        out = filter_rider_focus(actors, max_live=0, max_ghosts=2, min_ghost_conf=0.25)
        self.assertEqual([a["track_id"] for a in out], [2, 3])

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(filter_rider_focus([]), [])


if __name__ == "__main__":
    unittest.main()
