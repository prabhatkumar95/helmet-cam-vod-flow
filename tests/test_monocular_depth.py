"""Unit tests for features/monocular_depth.py using Python stdlib unittest."""

import sys
import os

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest
import numpy as np

from src.features.monocular_depth import (
    sample_box_depth_m,
    relative_inv_depth_to_meters,
)


class TestSampleBoxDepthM(unittest.TestCase):
    """Tests for sample_box_depth_m torso-region median depth sampling."""

    def test_returns_exact_median_inside_torso_region(self):
        """Median depth is computed only inside the lower-center torso crop.

        Box (20, 20, 60, 80) -> bw=40, bh=60 so the patch is
        rows [41:74), cols [30:50). The patch alternates 4.0/8.0 per element,
        giving exactly 330 of each value -> median = 6.0.
        """
        depth_map = np.zeros((100, 100), dtype=np.float32)
        # Patch region: 33 rows x 20 cols = 660 elements, alternating 4.0 and 8.0
        rows, cols = np.meshgrid(np.arange(33), np.arange(20), indexing="ij")
        pattern = np.where((rows + cols) % 2 == 0, 4.0, 8.0).astype(np.float32)
        depth_map[41:74, 30:50] = pattern
        # Everything else (sky, edges) is a large distractor value
        depth_map[:41, :] = 200.0
        depth_map[74:, :] = 200.0
        depth_map[:, :30] = 200.0
        depth_map[:, 50:] = 200.0

        val = sample_box_depth_m(depth_map, (20.0, 20.0, 60.0, 80.0))
        self.assertEqual(val, 6.0)

    def test_ignores_sky_and_edge_pixels_outside_torso_region(self):
        """NaN sky and edge pixels outside the crop never affect the median."""
        depth_map = np.full((100, 100), np.nan, dtype=np.float32)  # sky/edges are NaN
        depth_map[41:74, 30:50] = 7.5  # torso patch has a clear value
        # A few finite distractors just outside the torso region
        depth_map[20:40, 30:50] = 99.0  # above cy1
        depth_map[74:80, 30:50] = 101.0  # below cy2

        val = sample_box_depth_m(depth_map, (20.0, 20.0, 60.0, 80.0), fallback_m=12.0)
        self.assertEqual(val, 7.5)

    def test_all_nan_patch_returns_fallback(self):
        """A patch with no finite pixels falls back to fallback_m."""
        depth_map = np.full((100, 100), np.nan, dtype=np.float32)
        self.assertEqual(sample_box_depth_m(depth_map, (20.0, 20.0, 60.0, 80.0)), 12.0)
        self.assertEqual(
            sample_box_depth_m(depth_map, (20.0, 20.0, 60.0, 80.0), fallback_m=9.5),
            9.5,
        )


class TestRelativeInvDepthToMeters(unittest.TestCase):
    """Tests for relative_inv_depth_to_meters inverse-depth -> meters mapping."""

    def test_preserves_shape_and_float32_dtype(self):
        """Output keeps the input shape and is float32."""
        inv_depth = np.random.default_rng(0).random((48, 64)).astype(np.float32)
        out = relative_inv_depth_to_meters(inv_depth)
        self.assertEqual(out.shape, (48, 64))
        self.assertEqual(out.dtype, np.float32)

    def test_higher_inv_depth_maps_to_smaller_distance(self):
        """Closer (higher inverse depth) yields a smaller meter distance than farther."""
        inv_depth = np.linspace(0.0, 1.0, 1000).astype(np.float32)
        out = relative_inv_depth_to_meters(inv_depth)
        nearest = float(out[int(np.argmax(inv_depth))])
        farthest = float(out[int(np.argmin(inv_depth))])
        self.assertLess(nearest, farthest)

    def test_respects_min_max_clamping_bounds(self):
        """All outputs lie within [min_dist_m, max_dist_m] for wide inputs."""
        inv_depth = np.linspace(0.0, 1.0, 500).astype(np.float32)
        for min_m, max_m in [(2.0, 30.0), (5.0, 8.0), (1.0, 100.0)]:
            with self.subTest(min_m=min_m, max_m=max_m):
                out = relative_inv_depth_to_meters(
                    inv_depth, min_dist_m=min_m, max_dist_m=max_m
                )
                self.assertGreaterEqual(float(out.min()), min_m)
                self.assertLessEqual(float(out.max()), max_m)

    def test_constant_map_returns_midpoint(self):
        """A degenerate (constant) map returns the midpoint 0.5*(min+max)."""
        inv_depth = np.full((32, 32), 0.37, dtype=np.float32)
        out = relative_inv_depth_to_meters(inv_depth, min_dist_m=4.0, max_dist_m=20.0)
        expected = 0.5 * (4.0 + 20.0)  # 12.0
        self.assertEqual(out.shape, (32, 32))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.all(out == np.float32(expected)))


if __name__ == "__main__":
    unittest.main()