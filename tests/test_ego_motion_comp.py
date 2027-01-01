"""Unit tests for ego_motion_comp module using Python stdlib unittest."""

import sys
import os

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest
import numpy as np

from src.features.ego_motion_comp import (
    make_ego_mask,
    classify_disturbance,
    compute_ego_compensated_flow,
    compute_hazard_sectors,
)


class TestMakeEgoMask(unittest.TestCase):
    """Tests for make_ego_mask function."""

    def test_make_ego_mask_shape_and_dtype(self):
        """Verify shape (120, 160) and dtype bool."""
        mask = make_ego_mask(120, 160, bottom_frac=0.15)
        self.assertEqual(mask.shape, (120, 160))
        self.assertEqual(mask.dtype, bool)

    def test_make_ego_mask_bottom_strip_false(self):
        """Verify bottom strip is all False."""
        mask = make_ego_mask(120, 160, bottom_frac=0.15)
        # Bottom 15% of rows (rows 108-119) should be False
        bottom_start = int(120 * (1.0 - 0.15))
        self.assertTrue(np.all(mask[bottom_start:, :].flatten() == False))

    def test_make_ego_mask_upper_region_true(self):
        """Verify upper region is all True."""
        mask = make_ego_mask(120, 160, bottom_frac=0.15)
        # Upper region (rows 0-107) should be True
        bottom_start = int(120 * (1.0 - 0.15))
        self.assertTrue(np.all(mask[:bottom_start, :].flatten() == True))

    def test_make_ego_mask_bottom_frac_zero(self):
        """Verify no masking when bottom_frac is 0."""
        mask = make_ego_mask(120, 160, bottom_frac=0.0)
        self.assertTrue(np.all(mask.flatten() == True))


class TestClassifyDisturbance(unittest.TestCase):
    """Tests for classify_disturbance function."""

    def test_classify_disturbance_steady(self):
        """Test returns 'steady' for normal values."""
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
        )
        self.assertEqual(result, "steady")

    def test_classify_disturbance_head_turn(self):
        """Test returns 'head_turn' for large pan."""
        result = classify_disturbance(
            pan_px=15.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
        )
        self.assertEqual(result, "head_turn")

    def test_classify_disturbance_temporal_jerk_ignores_steady_mount_pitch(self):
        """Large steady tilt with small frame-to-frame jerk should remain 'steady'."""
        result = classify_disturbance(
            pan_px=1.0,
            tilt_px=24.0,
            roll_deg=0.4,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
            prev_tilt_px=22.0,
            tilt_jerk_thresh=12.0,
        )
        self.assertEqual(result, "steady")

    def test_classify_disturbance_temporal_jerk_triggers_on_bump(self):
        """Sudden pitch jump exceeding tilt_jerk_thresh should trigger 'severe_shake_or_bump'."""
        result = classify_disturbance(
            pan_px=1.0,
            tilt_px=25.0,
            roll_deg=0.4,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
            prev_tilt_px=8.0,
            tilt_jerk_thresh=12.0,
        )
        self.assertEqual(result, "severe_shake_or_bump")

    def test_classify_disturbance_severe_shake_or_bump(self):
        """Test returns 'severe_shake_or_bump' for large tilt or roll."""
        # Test with large tilt
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=12.0,
            roll_deg=0.5,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
        )
        self.assertEqual(result, "severe_shake_or_bump")

        # Test with large roll
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=3.0,
            inlier_ratio=0.8,
            epipolar_inlier_ratio=0.9,
        )
        self.assertEqual(result, "severe_shake_or_bump")

    def test_classify_disturbance_high_parallax(self):
        """Test returns 'high_parallax' for low inlier_ratio but good epipolar."""
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.2,
            epipolar_inlier_ratio=0.7,
        )
        self.assertEqual(result, "high_parallax")

    def test_classify_disturbance_unreliable_fit(self):
        """Test returns 'unreliable_fit' for low inlier ratios."""
        # Both inlier ratios below threshold
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.2,
            epipolar_inlier_ratio=0.2,
        )
        self.assertEqual(result, "unreliable_fit")

        # Inlier ratio below threshold, epipolar above
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.2,
            epipolar_inlier_ratio=0.8,
        )
        self.assertEqual(result, "high_parallax")

    def test_classify_disturbance_unreliable_fit_both_low(self):
        """Test returns 'unreliable_fit' when both ratios are low."""
        result = classify_disturbance(
            pan_px=2.0,
            tilt_px=1.0,
            roll_deg=0.5,
            inlier_ratio=0.2,
            epipolar_inlier_ratio=0.1,
        )
        self.assertEqual(result, "unreliable_fit")


class TestComputeEgoCompensatedFlowConstantTranslation(unittest.TestCase):
    """Tests for compute_ego_compensated_flow with constant translation flow."""

    def test_constant_translation_flow(self):
        """
        Test with constant translation flow (u=8.0, v=-3.0).
        Verifies pan_px ≈ 8.0, tilt_px ≈ -3.0, homography_res_median_mag < 0.5,
        epipolar_median_err < 0.5, and inlier_ratio > 0.9.
        """
        # Use a larger image to ensure enough grid points for Fundamental Matrix
        flow = np.full((240, 320, 2), 8.0, dtype=np.float32)
        flow[..., 1] = -3.0

        result = compute_ego_compensated_flow(flow)

        # Verify pan_px is close to 8.0
        self.assertAlmostEqual(result.pan_px, 8.0, delta=0.5)

        # Verify tilt_px is close to -3.0
        self.assertAlmostEqual(result.tilt_px, -3.0, delta=0.5)

        # Verify homography_res_median_mag < 0.5
        self.assertLess(result.homography_res_median_mag, 0.5)

        # Verify epipolar_median_err < 0.5
        self.assertLess(result.epipolar_median_err, 0.5)

        # Verify inlier_ratio > 0.9
        self.assertGreater(result.inlier_ratio, 0.9)

    def test_constant_translation_flow_shape(self):
        """Verify output shapes are correct."""
        # Use larger image to ensure enough grid points
        flow = np.full((240, 320, 2), 8.0, dtype=np.float32)
        flow[..., 1] = -3.0

        result = compute_ego_compensated_flow(flow)

        self.assertEqual(result.homography.shape, (3, 3))
        self.assertEqual(result.ego_flow.shape, (240, 320, 2))
        self.assertEqual(result.residual_flow.shape, (240, 320, 2))
        self.assertEqual(result.median_residual_flow.shape, (240, 320, 2))
        self.assertEqual(result.epipolar_residual.shape, (240, 320))
        self.assertIsInstance(result.epipolar_inlier_ratio, float)
        self.assertIsInstance(result.pan_px, float)
        self.assertIsInstance(result.tilt_px, float)
        self.assertIsInstance(result.roll_deg, float)
        self.assertIsInstance(result.scale, float)
        self.assertIsInstance(result.inlier_ratio, float)
        self.assertIsInstance(result.raw_median_mag, float)
        self.assertIsInstance(result.median_res_median_mag, float)
        self.assertIsInstance(result.homography_res_median_mag, float)
        self.assertIsInstance(result.epipolar_median_err, float)
        self.assertIsInstance(result.disturbance_flag, str)


class TestComputeEgoCompensatedFlowWithMovingPatch(unittest.TestCase):
    """Tests for compute_ego_compensated_flow with a moving patch."""

    def test_residual_with_moving_patch(self):
        """
        Test with constant flow plus a 20x20 moving patch (u += 15.0 at [40:60, 60:80]).
        Verifies residual magnitude inside the patch is clearly greater than background.
        """
        # Use a larger image to ensure enough grid points for Fundamental Matrix
        flow = np.full((240, 320, 2), 8.0, dtype=np.float32)
        flow[..., 1] = -3.0

        # Add moving patch at [40:60, 60:80]
        flow[40:60, 60:80, 0] += 15.0

        result = compute_ego_compensated_flow(flow)

        # Compute residual magnitudes
        residual_magnitude = np.hypot(
            result.residual_flow[..., 0],
            result.residual_flow[..., 1],
        )

        # Background residual (outside the moving patch) - exclude the patch area
        # Patch is at y:40:60, x:60:80
        y_start, y_end = 40, 60
        x_start, x_end = 60, 80

        # Create boolean masks
        y_mask = np.concatenate([
            np.zeros(y_start, dtype=bool),
            np.ones(y_end - y_start, dtype=bool),
            np.zeros(240 - y_end, dtype=bool),
        ])
        x_mask = np.concatenate([
            np.zeros(x_start, dtype=bool),
            np.ones(x_end - x_start, dtype=bool),
            np.zeros(320 - x_end, dtype=bool),
        ])

        # Background is where both masks are True
        background_mask = y_mask[:, np.newaxis] & x_mask[np.newaxis, :]
        background_res = residual_magnitude[background_mask]

        # Inside the moving patch region [40:60, 60:80]
        patch_res = residual_magnitude[y_start:y_end, x_start:x_end]

        # Background median
        background_median = float(np.median(background_res))

        # Patch median
        patch_median = float(np.median(patch_res))

        # Patch residual should be clearly greater than background (> 5.0)
        self.assertGreater(patch_median, 5.0)

    def test_residual_shapes_with_patch(self):
        """Verify output shapes are correct."""
        # Use larger image to ensure enough grid points
        flow = np.full((240, 320, 2), 8.0, dtype=np.float32)
        flow[..., 1] = -3.0
        flow[40:60, 60:80, 0] += 15.0

        result = compute_ego_compensated_flow(flow)

        self.assertEqual(result.homography.shape, (3, 3))
        self.assertEqual(result.ego_flow.shape, (240, 320, 2))
        self.assertEqual(result.residual_flow.shape, (240, 320, 2))
        self.assertEqual(result.median_residual_flow.shape, (240, 320, 2))
        self.assertEqual(result.epipolar_residual.shape, (240, 320))


class TestComputeHazardSectors(unittest.TestCase):
    """Tests for compute_hazard_sectors function."""

    def test_hazard_sectors_shapes(self):
        """Verify output shapes for (H, W, 2) vector input."""
        residual_flow = np.random.randn(120, 160, 2).astype(np.float32)
        energy, mean_vec = compute_hazard_sectors(
            residual_flow,
            num_azimuth=5,
            num_depth=2,
        )

        self.assertEqual(energy.shape, (2, 5))
        self.assertEqual(mean_vec.shape, (2, 5, 2))

    def test_hazard_sectors_bounds(self):
        """Verify energy values are in [0, 1] bounds."""
        residual_flow = np.random.randn(120, 160, 2).astype(np.float32)
        energy, mean_vec = compute_hazard_sectors(
            residual_flow,
            num_azimuth=5,
            num_depth=2,
        )

        self.assertTrue(np.all(energy >= 0.0))
        self.assertTrue(np.all(energy <= 1.0))

    def test_hazard_sectors_mean_vec_none_for_scalar(self):
        """Verify mean_vec is None for 2D scalar input."""
        residual_map = np.random.randn(120, 160).astype(np.float32)
        energy, mean_vec = compute_hazard_sectors(
            residual_map,
            num_azimuth=5,
            num_depth=2,
        )

        self.assertIsNone(mean_vec)
        self.assertEqual(energy.shape, (2, 5))

    def test_hazard_sectors_energy_bounds_for_scalar(self):
        """Verify energy values are in [0, 1] bounds for scalar input."""
        residual_map = np.random.randn(120, 160).astype(np.float32)
        energy, mean_vec = compute_hazard_sectors(
            residual_map,
            num_azimuth=5,
            num_depth=2,
        )

        self.assertTrue(np.all(energy >= 0.0))
        self.assertTrue(np.all(energy <= 1.0))


if __name__ == "__main__":
    unittest.main()
