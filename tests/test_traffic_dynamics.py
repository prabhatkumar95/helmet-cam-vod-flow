"""Unit tests for features/traffic_dynamics.py using Python stdlib unittest."""

import sys
import os

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest
import numpy as np

from src.features.traffic_dynamics import (
    RollingEgoState,
    TrackBuffer,
    TrackState,
    classify_track_trend,
    build_trajectory_attention_map,
    EMAAttentionSmoother,
    classify_traffic_regime,
)
from src.evaluation.direction_metrics import normalize_distribution


class TestRollingEgoState(unittest.TestCase):
    """Tests for RollingEgoState sliding-window regime estimator."""

    def test_stopped_when_mean_raw_below_one(self):
        """Low raw motion magnitude across the window yields 'stopped'."""
        res = RollingEgoState()
        tag1 = res.update(pan_px=0.2, tilt_px=0.0, roll_deg=0.0, raw_mag=0.9)
        tag2 = res.update(pan_px=0.1, tilt_px=0.0, roll_deg=0.0, raw_mag=0.8)
        self.assertEqual(tag1, "stopped")
        self.assertEqual(tag2, "stopped")

    def test_steady_cruise_on_gentle_consistent_motion(self):
        """Gentle, consistent motion (raw_mag=5.0, pan=1.0, tilt=0.0, roll=0.1) stays 'steady_cruise'."""
        res = RollingEgoState()
        tags = [
            res.update(pan_px=1.0, tilt_px=0.0, roll_deg=0.1, raw_mag=5.0)
            for _ in range(5)
        ]
        self.assertTrue(all(t == "steady_cruise" for t in tags), msg=str(tags))

    def test_bump_or_shock_on_sudden_tilt_jerk(self):
        """A sudden tilt jump (jerk >= 12.0 px) triggers 'bump_or_shock'."""
        res = RollingEgoState()
        res.update(pan_px=0.0, tilt_px=0.0, roll_deg=0.0, raw_mag=5.0)  # baseline, jerk = 0
        tag = res.update(pan_px=0.0, tilt_px=12.0, roll_deg=0.0, raw_mag=5.0)  # jerk = 12.0
        self.assertEqual(tag, "bump_or_shock")

    def test_bump_or_shock_on_large_roll(self):
        """Large absolute roll (>= 3.0 deg) triggers 'bump_or_shock'."""
        res = RollingEgoState()
        tag = res.update(pan_px=0.0, tilt_px=0.0, roll_deg=3.5, raw_mag=5.0)
        self.assertEqual(tag, "bump_or_shock")

    def test_sustained_head_check_with_four_large_pans_in_six_frames(self):
        """Four consistent large pans (>= 10 px) among the last 6 frames -> 'sustained_head_check'."""
        res = RollingEgoState()
        pans = [12.0, 12.0, 12.0, 12.0, 1.0, 1.0]
        tags = [
            res.update(pan_px=p, tilt_px=0.0, roll_deg=0.0, raw_mag=5.0)
            for p in pans
        ]
        # Once 4 large pans are in the recent window the regime latches to head check
        self.assertEqual(tags[3], "sustained_head_check")
        self.assertEqual(tags[-1], "sustained_head_check")

    def test_turning_or_weaving_on_mean_pan(self):
        """Mean |pan| >= 5.0 px (without head check or bump) yields 'turning_or_weaving'."""
        res = RollingEgoState()
        tags = [
            res.update(pan_px=6.0, tilt_px=0.0, roll_deg=0.0, raw_mag=5.0)
            for _ in range(3)
        ]
        self.assertEqual(tags[-1], "turning_or_weaving")

    def test_turning_or_weaving_on_mean_roll(self):
        """Mean |roll| >= 1.5 deg (without head check or bump) yields 'turning_or_weaving'."""
        res = RollingEgoState()
        tags = [
            res.update(pan_px=1.0, tilt_px=0.0, roll_deg=2.0, raw_mag=5.0)
            for _ in range(3)
        ]
        self.assertEqual(tags[-1], "turning_or_weaving")


class TestTrackBuffer(unittest.TestCase):
    """Tests for TrackBuffer history storage and pruning."""

    def test_update_stores_history_and_trail(self):
        """update() stores (t_s, cx, cy, area, cls_name); trail_xy() returns (cx, cy) pairs."""
        buf = TrackBuffer(max_age_s=5.0)
        buf.update(1, 0.5, (10.0, 20.0, 30.0, 40.0), "car")

        hist = buf.tracks[1]
        self.assertEqual(len(hist), 1)
        t_s, cx, cy, area, cls_name = hist[0]
        self.assertAlmostEqual(t_s, 0.5)
        self.assertAlmostEqual(cx, 20.0)  # (10 + 30) / 2
        self.assertAlmostEqual(cy, 30.0)  # (20 + 40) / 2
        self.assertAlmostEqual(area, 400.0)  # (30-10) * (40-20)
        self.assertEqual(cls_name, "car")
        self.assertEqual(buf.trail_xy(1), [(20.0, 30.0)])

        # A second observation appends to the trail in time order
        buf.update(1, 1.0, (50.0, 60.0, 70.0, 80.0), "car")
        self.assertEqual(buf.trail_xy(1), [(20.0, 30.0), (60.0, 70.0)])

    def test_prune_removes_old_entries_and_dead_tracks(self):
        """prune() drops entries older than current_t_s - max_age_s and deletes tracks with no live entries."""
        buf = TrackBuffer(max_age_s=2.0)
        buf.update(1, 0.0, (10.0, 10.0, 20.0, 20.0), "car")
        buf.update(2, 0.5, (30.0, 30.0, 40.0, 40.0), "person")
        buf.update(1, 1.0, (12.0, 10.0, 22.0, 20.0), "car")
        # All updates fall within the age horizon so far
        self.assertEqual(sorted(buf.tracks.keys()), [1, 2])

        # cutoff = 2.6 - 2.0 = 0.6: track 2's only entry (t=0.5) expires -> dead track
        buf.prune(2.6)
        self.assertNotIn(2, buf.tracks)
        self.assertEqual(buf.trail_xy(2), [])
        self.assertIn(1, buf.tracks)
        times = [item[0] for item in buf.tracks[1]]
        self.assertEqual(times, [1.0])  # t=0.0 pruned, t=1.0 kept


class TestTrackBufferEgoComp(unittest.TestCase):
    """Tests for TrackBuffer camera-ego compensation: apply_ego_shift / apply_ego_homography."""

    # Reference geometry built by _buffer():
    #   track 1 "car": centers (100, 50) at t=0.0 and (110, 60) at t=0.5, area 1600 each
    #   track 2 "person": center (40, 20) at t=0.25, area 400

    def _buffer(self):
        """Two tracks with known positions, areas and labels for shift/warp assertions."""
        buf = TrackBuffer(max_age_s=5.0)
        buf.update(1, 0.0, (80.0, 30.0, 120.0, 70.0), "car")
        buf.update(1, 0.5, (90.0, 40.0, 130.0, 80.0), "car")
        buf.update(2, 0.25, (30.0, 10.0, 50.0, 30.0), "person")
        return buf

    def _untouched(self):
        """Expected tracks dict matching the unmodified _buffer() state."""
        return {
            1: [(0.0, 100.0, 50.0, 1600.0, "car"), (0.5, 110.0, 60.0, 1600.0, "car")],
            2: [(0.25, 40.0, 20.0, 400.0, "person")],
        }

    def _assert_matches(self, buf, expected):
        """Assert buf.tracks equals expected: {tid: [(t_s, cx, cy, area, cls_name), ...]}."""
        self.assertEqual(sorted(buf.tracks.keys()), sorted(expected.keys()))
        for tid, exp_hist in expected.items():
            got = buf.tracks[tid]
            self.assertEqual(len(got), len(exp_hist))
            for (t_g, cx_g, cy_g, a_g, c_g), (t_e, cx_e, cy_e, a_e, c_e) in zip(got, exp_hist):
                self.assertAlmostEqual(t_g, t_e)
                self.assertAlmostEqual(cx_g, cx_e)
                self.assertAlmostEqual(cy_g, cy_e)
                self.assertAlmostEqual(a_g, a_e)
                self.assertEqual(c_g, c_e)

    def test_apply_ego_shift_moves_all_points_and_preserves_metadata(self):
        """apply_ego_shift(dx, dy) translates every stored (cx, cy) while t_s, area, cls_name survive."""
        buf = self._buffer()
        buf.apply_ego_shift(-10.0, 5.0)
        self._assert_matches(buf, {
            1: [(0.0, 90.0, 55.0, 1600.0, "car"), (0.5, 100.0, 65.0, 1600.0, "car")],
            2: [(0.25, 30.0, 25.0, 400.0, "person")],
        })
        # Spot-check the public trail view too
        self.assertEqual(buf.trail_xy(1), [(90.0, 55.0), (100.0, 65.0)])
        self.assertEqual(buf.trail_xy(2), [(30.0, 25.0)])

    def test_apply_ego_shift_nonfinite_delta_is_noop(self):
        """NaN/inf in either delta component is a safe no-op; all positions stay untouched."""
        buf = self._buffer()
        for dx, dy in [
            (float("nan"), 1.0),
            (1.0, float("nan")),
            (float("inf"), 0.0),
            (0.0, -float("inf")),
        ]:
            with self.subTest(dx=dx, dy=dy):
                buf.apply_ego_shift(dx, dy)
                self._assert_matches(buf, self._untouched())

    def test_apply_ego_homography_translation_shifts_points(self):
        """Pure-translation H = [[1,0,-10],[0,1,5],[0,0,1]] maps (100, 50) -> (90, 55)."""
        buf = self._buffer()
        H = np.array([[1.0, 0.0, -10.0],
                      [0.0, 1.0, 5.0],
                      [0.0, 0.0, 1.0]])
        buf.apply_ego_homography(H)
        self._assert_matches(buf, {
            1: [(0.0, 90.0, 55.0, 1600.0, "car"), (0.5, 100.0, 65.0, 1600.0, "car")],
            2: [(0.25, 30.0, 25.0, 400.0, "person")],
        })

    def test_apply_ego_homography_identity_leaves_points_unchanged(self):
        """Identity H leaves every stored point exactly unchanged."""
        buf = self._buffer()
        buf.apply_ego_homography(np.eye(3))
        self._assert_matches(buf, self._untouched())

    def test_apply_ego_homography_wrong_shape_is_noop(self):
        """Matrices that are not 3x3 (2x2, 3x4, 4x4, flat, list) are rejected without mutation."""
        bad_matrices = [
            np.eye(2),
            np.ones((3, 4)),
            np.eye(4),
            np.array([1.0, 0.0, -10.0, 0.0, 1.0, 5.0, 0.0, 0.0, 1.0]),  # flat (9,)
            [[1.0, 0.0], [0.0, 1.0]],
        ]
        for H in bad_matrices:
            with self.subTest(shape=np.asarray(H).shape):
                buf = self._buffer()
                buf.apply_ego_homography(H)
                self._assert_matches(buf, self._untouched())

    def test_apply_ego_homography_nonfinite_matrix_is_noop(self):
        """A 3x3 H containing NaN or inf is a safe no-op."""
        bad_matrices = [
            ("nan-entry", np.array([[1.0, 0.0, np.nan], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])),
            ("inf-entry", np.array([[np.inf, 0.0, -10.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])),
        ]
        for label, H in bad_matrices:
            with self.subTest(case=label):
                buf = self._buffer()
                buf.apply_ego_homography(H)
                self._assert_matches(buf, self._untouched())

    def test_ego_shift_before_insert_keeps_stationary_object_stationary(self):
        """
        End-to-end: a stationary object whose raw box shifts by dx=-10 px from a camera
        pan stays motion_tag='stationary' when apply_ego_shift(-10, 0) compensates the
        stored trail before the new detection is inserted.
        """
        buf = TrackBuffer(max_age_s=5.0)
        buf.update(7, 0.0, (80.0, 30.0, 120.0, 70.0), "car")  # raw center (100, 50)

        # Control: without compensation the 10 px pan over 0.5 s looks like -20 px/s
        # apparent motion, above the 18 px/s stationary threshold -> not stationary.
        raw_hist = [(0.0, 100.0, 50.0, 1600.0, "car"), (0.5, 90.0, 50.0, 1600.0, "car")]
        control = classify_track_trend(7, raw_hist, img_w=160, img_h=90)
        self.assertNotEqual(control.motion_tag, "stationary")

        # Compensate the stored history for the pan, THEN insert the new raw detection.
        buf.apply_ego_shift(-10.0, 0.0)
        buf.update(7, 0.5, (70.0, 30.0, 110.0, 70.0), "car")  # raw center (90, 50)

        state = classify_track_trend(7, buf.tracks[7], img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "stationary")
        self.assertAlmostEqual(state.vx, 0.0, places=6)
        self.assertLess(state.speed_px_s, 18.0)

    def test_homography_zoom_scales_area(self):
        """
        Regression: a zoom-like ego homography H = diag([1.1, 1.1, 1.0]) makes boxes
        appear ~21% larger. apply_ego_homography must compensate stored areas so a
        stationary object (raw 10x10 -> 11x11 over 0.1 s) shows ~0 area growth and
        stays 'stationary' instead of faking an approach spike.
        """
        buf = TrackBuffer(max_age_s=5.0)
        buf.update(1, 0.0, (0.0, 0.0, 10.0, 10.0), "car")  # center (5, 5), area 100

        # Camera zooms in: warp the stored trail, scaling area by det_2x2 / denom^2.
        buf.apply_ego_homography(np.diag([1.1, 1.1, 1.0]))

        # New detection at t=0.1: stationary object now measures 11x11 (area 121).
        buf.update(1, 0.1, (0.0, 0.0, 11.0, 11.0), "car")  # center (5.5, 5.5), area 121

        st = classify_track_trend(1, buf.tracks[1], img_w=160, img_h=90)
        self.assertAlmostEqual(st.area_growth_rate, 0.0, delta=0.05)
        self.assertEqual(st.motion_tag, "stationary")


class TestClassifyTrackTrend(unittest.TestCase):
    """Tests for classify_track_trend velocity/trend/projection estimation."""

    def test_single_point_history_is_stationary_at_observed_position(self):
        """A single observation yields 'stationary' with projection equal to the observed center."""
        state = classify_track_trend(
            1, [(0.0, 100.0, 50.0, 400.0, "person")], img_w=160, img_h=90
        )
        self.assertEqual(state.motion_tag, "stationary")
        self.assertEqual(state.vx, 0.0)
        self.assertEqual(state.vy, 0.0)
        self.assertEqual(state.proj_x, 100.0)
        self.assertEqual(state.proj_y, 50.0)

    def test_approaching_when_area_grows(self):
        """Sustained box-area growth (per-step log-growth >= 0.35 /s) yields 'approaching'.

        Note: a bare two-point window is intentionally capped at +/-0.30 /s (below the
        0.35 approach threshold) by classify_track_trend, so the trend is exercised here
        with a sustained 3-frame history through the step-wise median path.
        """
        history = [
            (0.0, 100.0, 50.0, 100.0, "car"),
            (0.5, 100.0, 50.0, 400.0, "car"),
            (1.0, 100.0, 50.0, 1000.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "approaching")
        self.assertGreater(state.area_growth_rate, 0.35)

    def test_receding_when_area_shrinks(self):
        """Sustained box-area shrink yields 'receding' (3-frame history via median path)."""
        history = [
            (0.0, 100.0, 50.0, 1000.0, "car"),
            (0.5, 100.0, 50.0, 400.0, "car"),
            (1.0, 100.0, 50.0, 100.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "receding")
        self.assertLess(state.area_growth_rate, -0.35)

    def test_single_frame_merge_area_spike(self):
        """Regression: a one-frame area spike (detection merge) must NOT read as 'approaching'.

        5 steady frames at area 1000, one jump to 1800, then steady 1800: the step-wise
        median growth stays near 0, so the spike is rejected instead of faking approach.
        """
        history = [
            (0.0, 100.0, 50.0, 1000.0, "car"),
            (0.1, 100.0, 50.0, 1000.0, "car"),
            (0.2, 100.0, 50.0, 1000.0, "car"),
            (0.3, 100.0, 50.0, 1000.0, "car"),
            (0.4, 100.0, 50.0, 1000.0, "car"),
            (0.5, 100.0, 50.0, 1800.0, "car"),  # single-frame spike
            (0.6, 100.0, 50.0, 1800.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertNotEqual(state.motion_tag, "approaching")
        self.assertLess(state.area_growth_rate, 0.35)

    def test_sustained_closing_still_approaching(self):
        """Regression: genuine sustained closing (10% area growth per 0.1 s step) stays 'approaching'."""
        areas = [100.0 * (1.1 ** i) for i in range(6)]
        history = [(0.1 * i, 100.0, 50.0, a, "car") for i, a in enumerate(areas)]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "approaching")
        self.assertGreater(state.area_growth_rate, 0.35)

    def test_crossing_in_left_to_right(self):
        """Actor left of image center moving right with vx >= 28 px/s yields 'crossing_in'."""
        history = [
            (0.0, 30.0, 50.0, 400.0, "car"),
            (1.0, 60.0, 50.0, 400.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "crossing_in")
        self.assertGreaterEqual(state.vx, 28.0)

    def test_crossing_in_right_to_left(self):
        """Actor right of image center moving left with vx <= -28 px/s yields 'crossing_in'."""
        history = [
            (0.0, 130.0, 50.0, 400.0, "car"),
            (1.0, 100.0, 50.0, 400.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "crossing_in")
        self.assertLessEqual(state.vx, -28.0)

    def test_stationary_when_slow_and_no_growth(self):
        """Speed below 18 px/s with negligible area growth yields 'stationary'."""
        history = [
            (0.0, 100.0, 50.0, 400.0, "car"),
            (1.0, 104.0, 51.0, 410.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "stationary")
        self.assertLess(state.speed_px_s, 18.0)

    def test_parallel_for_vertical_motion(self):
        """Steady vertical motion without crossing/approach trends yields 'parallel'."""
        history = [
            (0.0, 100.0, 20.0, 400.0, "car"),
            (1.0, 100.0, 60.0, 400.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "parallel")
        self.assertGreater(state.speed_px_s, 18.0)

    def test_parallel_for_outward_horizontal_motion(self):
        """Steady outward horizontal motion (away from center) yields 'parallel'."""
        history = [
            (0.0, 100.0, 50.0, 400.0, "car"),
            (1.0, 140.0, 50.0, 400.0, "car"),
        ]
        state = classify_track_trend(1, history, img_w=160, img_h=90)
        self.assertEqual(state.motion_tag, "parallel")

    def test_projection_clipped_to_lower_bounds(self):
        """Projected positions are clipped to 0 when the extrapolation leaves the frame."""
        history = [
            (0.0, 6.0, 6.0, 400.0, "car"),
            (1.0, 2.0, 2.0, 400.0, "car"),
        ]
        # vx = -4, vy = -4, horizon 0.7 s -> raw projection (-0.8, -0.8) -> clipped to (0, 0)
        state = classify_track_trend(1, history, img_w=160, img_h=90, horizon_s=0.7)
        self.assertAlmostEqual(state.proj_x, 0.0, places=6)
        self.assertAlmostEqual(state.proj_y, 0.0, places=6)

    def test_projection_clipped_to_upper_bounds(self):
        """Projected positions are clipped to (img_w - 1, img_h - 1) near the far edge."""
        history = [
            (0.0, 155.0, 85.0, 400.0, "car"),
            (1.0, 158.0, 88.0, 400.0, "car"),
        ]
        # vx = 3, vy = 3, horizon 0.7 s -> raw projection (160.1, 90.1) -> clipped to (159, 89)
        state = classify_track_trend(1, history, img_w=160, img_h=90, horizon_s=0.7)
        self.assertAlmostEqual(state.proj_x, 159.0, places=6)
        self.assertAlmostEqual(state.proj_y, 89.0, places=6)


class TestBuildTrajectoryAttentionMap(unittest.TestCase):
    """Tests for build_trajectory_attention_map focus-direction distribution."""

    def test_empty_tracks_returns_normalized_center_prior(self):
        """With no track states the fallback center prior is a valid (h, w) distribution."""
        hm = build_trajectory_attention_map(90, 160, [])
        self.assertEqual(hm.shape, (90, 160))
        self.assertTrue(np.all(hm >= 0.0))
        self.assertAlmostEqual(float(hm.sum()), 1.0, delta=1e-5)
        # Fallback prior peaks at the image center
        row, col = np.unravel_index(int(np.argmax(hm)), hm.shape)
        self.assertLessEqual(abs(row - 44.5), 2.0)
        self.assertLessEqual(abs(col - 79.5), 2.0)

    def test_approaching_track_peak_near_projection(self):
        """An approaching track's salience places the distribution peak at its projected position."""
        st = TrackState(
            track_id=1,
            cls_name="car",
            cx=120.0,
            cy=30.0,
            vx=0.0,
            vy=0.0,
            area_growth_rate=1.5,
            speed_px_s=0.0,
            motion_tag="approaching",
            salience=2.0,
            proj_x=120.0,
            proj_y=30.0,
        )
        hm = build_trajectory_attention_map(90, 160, [st])
        self.assertEqual(hm.shape, (90, 160))
        self.assertTrue(np.all(hm >= 0.0))
        self.assertAlmostEqual(float(hm.sum()), 1.0, delta=1e-5)
        row, col = np.unravel_index(int(np.argmax(hm)), hm.shape)
        self.assertLessEqual(abs(row - 30.0), 2.0)
        self.assertLessEqual(abs(col - 120.0), 2.0)


class TestEMAAttentionSmoother(unittest.TestCase):
    """Tests for EMAAttentionSmoother temporal smoothing."""

    def test_invalid_alpha_raises_value_error(self):
        """alpha must lie in (0, 1]; 0.0 and 1.5 are rejected."""
        with self.assertRaises(ValueError):
            EMAAttentionSmoother(alpha=0.0)
        with self.assertRaises(ValueError):
            EMAAttentionSmoother(alpha=1.5)

    def test_output_is_normalized(self):
        """Smoothed output is a valid non-negative distribution summing to 1.0."""
        rng = np.random.default_rng(7)
        hm = rng.random((90, 160)).astype(np.float32)
        smoother = EMAAttentionSmoother(alpha=0.35)
        out = smoother.update(hm)
        self.assertEqual(out.shape, (90, 160))
        self.assertTrue(np.all(out >= 0.0))
        self.assertAlmostEqual(float(out.sum()), 1.0, delta=1e-5)

    def test_smooths_between_old_and_new_peaks(self):
        """After one step onto a new map, mass at the new peak is strictly between old and new values."""
        hm_old = np.zeros((90, 160), dtype=np.float32)
        hm_old[45, 40] = 1.0  # mass on the left
        hm_new = np.zeros((90, 160), dtype=np.float32)
        hm_new[45, 120] = 1.0  # mass on the right

        smoother = EMAAttentionSmoother(alpha=0.35)
        smoother.update(hm_old)
        out = smoother.update(hm_new)

        norm_old = normalize_distribution(hm_old)
        norm_new = normalize_distribution(hm_new)
        # At the new peak the blend sits strictly between the old map's value (0.0)
        # and the new map's value (1.0); with a point-mass prior it equals alpha.
        self.assertGreater(float(out[45, 120]), float(norm_old[45, 120]))
        self.assertLess(float(out[45, 120]), float(norm_new[45, 120]))
        self.assertAlmostEqual(float(out[45, 120]), 0.35, delta=1e-3)
        self.assertAlmostEqual(float(out.sum()), 1.0, delta=1e-5)

    def test_reset_returns_normalized_input_directly(self):
        """reset() clears internal state so the next update passes the normalized input through."""
        rng = np.random.default_rng(3)
        hm_a = rng.random((30, 40)).astype(np.float32) + 0.1
        hm_b = rng.random((30, 40)).astype(np.float32) + 0.1

        smoother = EMAAttentionSmoother(alpha=0.5)
        smoother.update(hm_a)
        smoother.reset()
        out = smoother.update(hm_b)

        expected = normalize_distribution(hm_b)
        self.assertTrue(np.allclose(out, expected, atol=1e-6))
        self.assertAlmostEqual(float(out.sum()), 1.0, delta=1e-5)


class TestClassifyTrafficRegime(unittest.TestCase):
    """Tests for classify_traffic_regime scene-level traffic states."""

    def test_stopped_congestion(self):
        """Stopped ego with a cluster of static actors is 'stopped_congestion'."""
        regime = classify_traffic_regime(n_actors=5, n_dynamic=0, ego_regime="stopped")
        self.assertEqual(regime, "stopped_congestion")

    def test_dense_crawl(self):
        """Many actors with few dynamic ones while cruising is 'dense_crawl'."""
        regime = classify_traffic_regime(n_actors=10, n_dynamic=2, ego_regime="steady_cruise")
        self.assertEqual(regime, "dense_crawl")

    def test_active_mixed_traffic(self):
        """Several dynamic actors among moderate traffic is 'active_mixed_traffic'."""
        regime = classify_traffic_regime(n_actors=4, n_dynamic=3, ego_regime="steady_cruise")
        self.assertEqual(regime, "active_mixed_traffic")

    def test_light_flowing(self):
        """Sparse dynamic traffic while cruising is 'light_flowing'."""
        regime = classify_traffic_regime(n_actors=2, n_dynamic=1, ego_regime="steady_cruise")
        self.assertEqual(regime, "light_flowing")


if __name__ == "__main__":
    unittest.main()
