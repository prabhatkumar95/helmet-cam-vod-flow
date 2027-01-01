"""Pure-CPU unit tests for src.features.drivable_area."""

import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.features.drivable_area import (
    compute_corridor_open_ratio,
    default_road_prompt_points,
    fuse_drivable_masks,
    render_drivable_overlay,
    subtract_actor_masks,
)


class TestDrivableArea(unittest.TestCase):
    def test_default_road_prompt_points(self):
        pts, lbls = default_road_prompt_points(640, 360, include_negatives=True)
        self.assertEqual(pts.shape, (7, 2))
        self.assertEqual(lbls.shape, (7,))
        self.assertEqual(int((lbls == 1).sum()), 4)
        self.assertEqual(int((lbls == 0).sum()), 3)
        # Positive points stay in lower road band; negatives in upper sky band
        self.assertTrue(np.all(pts[lbls == 1, 1] > 200))
        self.assertTrue(np.all(pts[lbls == 0, 1] < 80))

    def test_subtract_actor_masks_carves_polygon(self):
        road = np.ones((100, 100), dtype=np.uint8)
        poly = np.array([[40, 40], [60, 40], [60, 60], [40, 60]], dtype=np.int32)
        free = subtract_actor_masks(road, [poly])
        self.assertEqual(int(free[50, 50]), 0)
        self.assertEqual(int(free[10, 10]), 1)
        self.assertLess(int(free.sum()), int(road.sum()))

    def test_compute_corridor_open_ratio(self):
        free = np.zeros((100, 300), dtype=np.uint8)
        # Only LEFT third open in lower band
        free[50:86, :99] = 1
        ratios = compute_corridor_open_ratio(free)
        self.assertEqual(ratios["LEFT"], 1.0)
        self.assertEqual(ratios["CENTER"], 0.0)
        self.assertEqual(ratios["RIGHT"], 0.0)

    def test_render_drivable_overlay_shape_and_dtype(self):
        bgr = np.zeros((180, 320, 3), dtype=np.uint8)
        free = np.zeros((180, 320), dtype=np.uint8)
        free[100:170, 40:280] = 1
        out = render_drivable_overlay(bgr, free)
        self.assertEqual(out.shape, bgr.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out.sum()), 0)

    def test_fuse_drivable_masks_handles_collapses(self):
        full = np.ones((100, 100), dtype=np.uint8)
        empty = np.zeros((100, 100), dtype=np.uint8)
        m, tag = fuse_drivable_masks(full, full)
        self.assertEqual(tag, "sam_preferred")
        self.assertIsNotNone(m)
        m, tag = fuse_drivable_masks(empty, full)
        self.assertEqual(tag, "sf_fallback_sam_collapse")
        self.assertEqual(int(m.sum()), int(full.sum()))
        m, tag = fuse_drivable_masks(full, empty)
        self.assertEqual(tag, "sam_fallback_sf_collapse")
        m, tag = fuse_drivable_masks(empty, empty)
        self.assertEqual(tag, "drop_both_collapsed")
        self.assertIsNone(m)

    def test_module_defers_ml_imports(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("ultralytics", sys.modules)
        self.assertNotIn("transformers", sys.modules)


if __name__ == "__main__":
    unittest.main()
