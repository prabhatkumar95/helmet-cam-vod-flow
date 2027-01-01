"""Unit tests for visualization/bev_renderer.py using Python stdlib unittest."""

import sys
import os

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest
import numpy as np

from src.visualization.bev_renderer import (
    project_ground_point,
    bev_to_canvas,
    render_bev_panel,
    render_tesla_bev_panel,
)


class TestProjectGroundPoint(unittest.TestCase):
    """Tests for project_ground_point monocular flat-ground inverse projection."""

    IMG_W, IMG_H = 200, 100

    def test_center_x_projects_to_zero_lateral(self):
        """A bottom-center point (cx == img_w / 2) has lat_m == 0.0 regardless of y2."""
        lat_m, fwd_m = project_ground_point(self.IMG_W / 2.0, 50.0, self.IMG_W, self.IMG_H)
        self.assertAlmostEqual(lat_m, 0.0, places=9)
        # fwd_m is a positive, finite distance ahead of the rider.
        self.assertGreater(fwd_m, 0.0)
        self.assertTrue(np.isfinite(fwd_m))

    def test_left_of_center_projects_negative_lateral(self):
        """Points left of the image center map to lat_m < 0 (left is negative)."""
        lat_m, _ = project_ground_point(self.IMG_W * 0.25, 50.0, self.IMG_W, self.IMG_H)
        self.assertLess(lat_m, 0.0)

    def test_right_of_center_projects_positive_lateral(self):
        """Points right of the image center map to lat_m > 0 (right is positive)."""
        lat_m, _ = project_ground_point(self.IMG_W * 0.75, 50.0, self.IMG_W, self.IMG_H)
        self.assertGreater(lat_m, 0.0)

    def test_lower_image_points_project_closer_forward(self):
        """A bottom point (larger y2) is closer (smaller fwd_m) than a higher point."""
        _, fwd_high = project_ground_point(self.IMG_W / 2.0, 40.0, self.IMG_W, self.IMG_H)
        _, fwd_low = project_ground_point(self.IMG_W / 2.0, 85.0, self.IMG_W, self.IMG_H)
        self.assertLess(fwd_low, fwd_high)

    def test_forward_distance_clamped_to_max_dist(self):
        """A point at/near the horizon saturates fwd_m at max_dist_m."""
        # y2 = 10 with img_h = 100 -> yn = 0.10 < horizon_frac (0.12) -> dy floors at 0.03
        # -> focal_k / dy = 5.2 / 0.03 ~= 173 m, clipped down to max_dist_m = 30.
        _, fwd_m = project_ground_point(self.IMG_W / 2.0, 10.0, self.IMG_W, self.IMG_H)
        self.assertEqual(fwd_m, 30.0)

    def test_forward_distance_clamped_to_min_dist(self):
        """When the raw inverse-perspective distance falls below min_dist_m it is raised to it."""
        # y2 = img_h (bottom) -> dy = 1.0 - 0.12 = 0.88 -> 5.2 / 0.88 ~= 5.9 m.
        # With min_dist_m = 8.0 the result must clamp up to 8.0.
        _, fwd_m = project_ground_point(
            self.IMG_W / 2.0, float(self.IMG_H), self.IMG_W, self.IMG_H, min_dist_m=8.0
        )
        self.assertEqual(fwd_m, 8.0)

    def test_forward_distance_stays_within_bounds(self):
        """For any y2 across the frame, fwd_m remains inside [min_dist_m, max_dist_m]."""
        for y2 in np.linspace(0.0, self.IMG_H, 25):
            with self.subTest(y2=float(y2)):
                _, fwd_m = project_ground_point(self.IMG_W / 2.0, float(y2), self.IMG_W, self.IMG_H)
                self.assertGreaterEqual(fwd_m, 2.0)
                self.assertLessEqual(fwd_m, 30.0)


class TestBevToCanvas(unittest.TestCase):
    """Tests for bev_to_canvas forward-meter -> pixel mapping."""

    CANVAS_W, CANVAS_H = 400, 600
    EGO_MARGIN = 56  # default ego_margin_px

    def test_origin_maps_to_center_and_ego_anchor(self):
        """(0.0, 0.0) maps to horizontal center canvas_w // 2 and py = canvas_h - ego_margin_px."""
        px, py = bev_to_canvas(0.0, 0.0, self.CANVAS_W, self.CANVAS_H)
        self.assertEqual(px, self.CANVAS_W // 2)
        self.assertEqual(py, self.CANVAS_H - self.EGO_MARGIN)

    def test_increasing_forward_moves_upward(self):
        """Larger fwd_m moves the pixel up the canvas (smaller py)."""
        _, py_near = bev_to_canvas(0.0, 5.0, self.CANVAS_W, self.CANVAS_H)
        _, py_far = bev_to_canvas(0.0, 20.0, self.CANVAS_W, self.CANVAS_H)
        self.assertLess(py_far, py_near)

    def test_negative_lateral_maps_left_of_center(self):
        """Negative lat_m maps to a pixel left of the horizontal center."""
        px, _ = bev_to_canvas(-5.0, 0.0, self.CANVAS_W, self.CANVAS_H)
        self.assertLess(px, self.CANVAS_W // 2)

    def test_positive_lateral_maps_right_of_center(self):
        """Positive lat_m maps to a pixel right of the horizontal center."""
        px, _ = bev_to_canvas(5.0, 0.0, self.CANVAS_W, self.CANVAS_H)
        self.assertGreater(px, self.CANVAS_W // 2)


class TestRenderBevPanel(unittest.TestCase):
    """Tests for render_bev_panel dark-mode BEV HUD rendering."""

    CANVAS_W, CANVAS_H = 400, 600
    CLASSES = ["auto_rickshaw", "car", "truck", "bus", "motorcycle", "handcart", "person", "dog"]
    TAGS = ["approaching", "crossing_in", "receding", "parallel", "stationary"]

    def test_tesla_alias_is_bev_panel(self):
        """The legacy render_tesla_bev_panel name is a direct alias of render_bev_panel."""
        self.assertIs(render_tesla_bev_panel, render_bev_panel)

    def test_empty_actors_returns_uint8_rgb_panel(self):
        """An empty actor list still returns a (canvas_h, canvas_w, 3) uint8 panel."""
        panel = render_bev_panel(self.CANVAS_W, self.CANVAS_H, [], "steady_cruise", "light_flowing")
        self.assertIsInstance(panel, np.ndarray)
        self.assertEqual(panel.shape, (self.CANVAS_H, self.CANVAS_W, 3))
        self.assertEqual(panel.dtype, np.uint8)

    def test_renders_all_indian_road_classes_and_motion_tags(self):
        """Every class x motion-tag combination renders cleanly to a valid panel."""
        actors = []
        idx = 0
        for cls_name in self.CLASSES:
            for tag in self.TAGS:
                actors.append({
                    "cls_name": cls_name,
                    "motion_tag": tag,
                    "lat_m": -8.0 + (idx % 9) * 2.0,   # keeps px inside the frame
                    "fwd_m": 5.0 + (idx % 7) * 2.5,     # keeps py inside the frame
                })
                idx += 1
        self.assertEqual(len(actors), len(self.CLASSES) * len(self.TAGS))

        panel = render_bev_panel(
            self.CANVAS_W, self.CANVAS_H, actors, "steady_cruise", "active_mixed_traffic",
            focus_com_x_norm=0.3,
        )
        self.assertIsInstance(panel, np.ndarray)
        self.assertEqual(panel.shape, (self.CANVAS_H, self.CANVAS_W, 3))
        self.assertEqual(panel.dtype, np.uint8)
        # Drawing happened: the panel is not a single uniform color.
        self.assertFalse(bool(np.all(panel == panel.reshape(-1, 3)[0])))

    def test_handles_trail_and_projection_bev_without_crashing(self):
        """Actors carrying trail_bev polylines and proj_bev velocity arrows render cleanly."""
        actors = [
            {
                "cls_name": "car",
                "motion_tag": "approaching",
                "lat_m": 2.0,
                "fwd_m": 12.0,
                "trail_bev": [(1.0, 16.0), (1.5, 14.0), (2.0, 12.0)],
                "proj_bev": (2.5, 8.0),  # arrow drawn for approaching/crossing tags
            },
            {
                "cls_name": "auto_rickshaw",
                "motion_tag": "crossing_in",
                "lat_m": -4.0,
                "fwd_m": 9.0,
                "trail_bev": [(-5.0, 12.0), (-4.5, 10.5), (-4.0, 9.0)],
                "proj_bev": (-3.0, 6.0),
            },
            {
                "cls_name": "person",
                "motion_tag": "stationary",
                "lat_m": 6.0,
                "fwd_m": 7.0,
                "trail_bev": [],          # empty trail -> no polyline, must not crash
                "proj_bev": (6.5, 5.0),   # proj ignored for non-approaching/crossing tags
            },
        ]
        panel = render_bev_panel(self.CANVAS_W, self.CANVAS_H, actors, "stopped", "stopped_congestion")
        self.assertIsInstance(panel, np.ndarray)
        self.assertEqual(panel.shape, (self.CANVAS_H, self.CANVAS_W, 3))
        self.assertEqual(panel.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()