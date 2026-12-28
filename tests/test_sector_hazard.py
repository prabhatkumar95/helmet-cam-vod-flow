"""Unit tests for the 5x2 lane-free sector hazard module."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__))))

from src.features.ego_motion_comp import compute_ego_compensated_flow
from src.features.sector_hazard import (
    boxes_to_sector_mask,
    build_sector_hazard_grid,
    classify_sector_motion,
)


class TestSectorHazard(unittest.TestCase):
    def test_classify_sector_motion_tags(self):
        self.assertEqual(classify_sector_motion(0.2, 0.3, azimuth_idx=2), "none")
        self.assertEqual(classify_sector_motion(0.5, 4.0, azimuth_idx=2), "approaching_or_oncoming")
        self.assertEqual(classify_sector_motion(3.0, 0.5, azimuth_idx=0), "crossing_in")
        self.assertEqual(classify_sector_motion(-3.0, 0.5, azimuth_idx=4), "crossing_in")
        self.assertEqual(classify_sector_motion(-3.0, 0.5, azimuth_idx=0), "parallel")

    def test_build_sector_hazard_grid_shapes_and_bounds(self):
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        flow[..., 0] = 5.0
        flow[40:70, 60:100, 1] += 10.0  # moving patch
        est = compute_ego_compensated_flow(flow, grid_step=16, ignore_bottom_frac=0.18)
        grid = build_sector_hazard_grid(est)
        self.assertEqual(grid.scores.shape, (2, 5))
        self.assertEqual(grid.effective_scores.shape, (2, 5))
        self.assertEqual(len(grid.motion_tags), 2)
        self.assertEqual(len(grid.motion_tags[0]), 5)
        self.assertTrue(np.all((grid.scores >= 0.0) & (grid.scores <= 1.0)))
        self.assertTrue(np.all((grid.effective_scores >= 0.0) & (grid.effective_scores <= 1.0)))

    def test_head_turn_uses_homography_and_sotif_scaling(self):
        flow = np.zeros((120, 160, 2), dtype=np.float32)
        flow[..., 0] = 18.0  # large pan -> head_turn
        est = compute_ego_compensated_flow(flow, grid_step=16, ignore_bottom_frac=0.18)
        grid = build_sector_hazard_grid(est)
        self.assertEqual(grid.disturbance_flag, "head_turn")
        self.assertEqual(grid.mode_used, "homography")
        self.assertAlmostEqual(grid.confidence_multiplier, 0.75, places=3)

    def test_boxes_to_sector_mask(self):
        # Single box in center near-band (x=280..360, y=320..380 on 480x640)
        boxes = np.array([[280.0, 320.0, 360.0, 380.0]])
        occ = boxes_to_sector_mask(boxes, img_h=480, img_w=640)
        self.assertEqual(occ.shape, (2, 5))
        self.assertTrue(occ[1, 2])
        self.assertEqual(int(occ.sum()), 1)


if __name__ == "__main__":
    unittest.main()
