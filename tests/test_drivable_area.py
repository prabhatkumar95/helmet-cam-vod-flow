"""Pure-CPU unit tests for src.features.drivable_area."""

import os
import sys
import unittest

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.features.drivable_area import (
    BEVRoadCorridorSmoother,
    RoadRibbonSmoother,
    compute_corridor_open_ratio,
    default_road_prompt_points,
    fit_bev_road_corridor,
    fit_road_ribbon,
    fuse_drivable_masks,
    render_drivable_overlay,
    render_road_ribbon,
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


def _trapezoid_mask_with_cutout(h: int = 360, w: int = 640) -> np.ndarray:
    """Synthetic trapezoid road (narrow at horizon, wide at bottom) with a
    rectangular vehicle cutout in the middle of the corridor."""
    mask = np.zeros((h, w), dtype=np.uint8)
    y_top, y_bot = 151, 345
    for y in range(y_top, y_bot + 1):
        t = (y - y_top) / float(y_bot - y_top)
        xl = int(round(260 + (80 - 260) * t))
        xr = int(round(380 + (560 - 380) * t))
        mask[y, xl:xr + 1] = 1
    mask[250:301, 290:351] = 0  # vehicle cutout, fully interior to the road
    return mask


class TestRoadRibbon(unittest.TestCase):
    def test_fit_road_ribbon_spans_cutout_and_converges(self):
        mask = _trapezoid_mask_with_cutout()
        poly = fit_road_ribbon(mask)
        self.assertIsNotNone(poly)
        self.assertEqual(poly.dtype, np.float32)
        self.assertEqual(poly.ndim, 2)
        self.assertEqual(poly.shape[1], 2)
        self.assertGreaterEqual(poly.shape[0], 8)
        self.assertEqual(poly.shape[0] % 2, 0)

        n = poly.shape[0] // 2
        left, right = poly[:n], poly[n:]  # left: bottom->top, right: top->bottom

        # Left edge descends in y (bottom->top); right edge ascends (top->bottom).
        self.assertTrue(np.all(np.diff(left[:, 1]) < 0))
        self.assertTrue(np.all(np.diff(right[:, 1]) > 0))

        # Coordinates stay inside the image.
        self.assertTrue(np.all(poly[:, 0] >= 0) and np.all(poly[:, 0] <= 639))
        self.assertTrue(np.all(poly[:, 1] >= 0) and np.all(poly[:, 1] <= 359))

        # Ribbon converges narrower at the top than at the bottom.
        width_bottom = float(right[-1, 0] - left[0, 0])
        width_top = float(right[0, 0] - left[-1, 0])
        self.assertGreater(width_bottom, width_top)
        self.assertGreater(width_bottom, 1.5 * width_top)

        # The envelope spans cleanly ACROSS the vehicle cutout: at every row
        # overlapping the cutout band, the edges stay outside the cutout.
        cut_rows = np.where((left[:, 1] >= 250) & (left[:, 1] <= 300))[0]
        self.assertGreater(len(cut_rows), 0)
        for i in cut_rows:
            self.assertLess(left[i, 0], 285.0)   # left edge left of cutout
            self.assertGreater(right[i, 0], 355.0)  # right edge right of cutout

    def test_fit_road_ribbon_empty_mask_returns_none(self):
        self.assertIsNone(fit_road_ribbon(np.zeros((360, 640), dtype=np.uint8)))

    def test_road_ribbon_smoother_ema_and_hold(self):
        a = np.zeros((4, 2), dtype=np.float32)
        b = np.full((4, 2), 100.0, dtype=np.float32)

        s = RoadRibbonSmoother(alpha=0.25)
        out = s.update(a)
        self.assertTrue(np.allclose(out, a))

        # EMA step: 0.25 * b + 0.75 * a = 25 (alpha weights the new frame).
        out = s.update(b)
        self.assertTrue(np.allclose(out, 25.0))

        # Brief None frames hold the previous ribbon (hold_frames = 6).
        for _ in range(6):
            held = s.update(None)
            self.assertIsNotNone(held)
            self.assertTrue(np.allclose(held, 25.0))
        # One frame beyond hold_frames the ribbon drops.
        self.assertIsNone(s.update(None))

        # After the drop, a fresh polygon is accepted directly.
        out = s.update(a)
        self.assertTrue(np.allclose(out, a))

        # reset() cleanly forgets state.
        s.update(b)
        s.reset()
        self.assertIsNone(s.update(None))

    def test_render_road_ribbon_output_valid(self):
        bgr = np.zeros((180, 320, 3), dtype=np.uint8)
        # Left edge bottom->top, right edge top->bottom (fit_road_ribbon layout).
        poly = np.array(
            [[40, 170], [130, 60], [190, 60], [280, 170]],
            dtype=np.float32,
        )
        out = render_road_ribbon(bgr, poly, alpha=0.16)
        self.assertEqual(out.shape, (180, 320, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out.sum()), 0)
        self.assertTrue(np.any(out != bgr))  # ribbon actually drawn

        out_none = render_road_ribbon(bgr, None)
        self.assertEqual(out_none.shape, bgr.shape)
        self.assertEqual(out_none.dtype, np.uint8)
        self.assertIsNot(out_none, bgr)  # returns a copy
        self.assertTrue(np.array_equal(out_none, bgr))


class TestBEVRoadCorridor(unittest.TestCase):
    def test_fit_bev_road_corridor_parallel_constant_width(self):
        mask = _trapezoid_mask_with_cutout()
        out = fit_bev_road_corridor(mask, 640, 360)
        self.assertIsNotNone(out)
        left, right = out
        self.assertEqual(len(left), 16)
        self.assertEqual(len(right), 16)

        # Depths span fwd_min_m -> fwd_max_m, strictly increasing.
        fwds = [f for _, f in left]
        self.assertAlmostEqual(fwds[0], -2.0, places=6)
        self.assertAlmostEqual(fwds[-1], 26.0, places=6)
        self.assertTrue(all(b > a for a, b in zip(fwds, fwds[1:])))
        self.assertEqual([f for _, f in right], fwds)

        # Parallel edges: constant width within 1e-4, clamped to [4.0, 11.5].
        widths = [r[0] - l[0] for l, r in zip(left, right)]
        for w in widths:
            self.assertGreaterEqual(w, 4.0 - 1e-9)
            self.assertLessEqual(w, 11.5 + 1e-9)
        self.assertLess(max(widths) - min(widths), 1e-4)

    def test_fit_bev_road_corridor_empty_mask_returns_none(self):
        empty = np.zeros((360, 640), dtype=np.uint8)
        self.assertIsNone(fit_bev_road_corridor(empty, 640, 360))
        self.assertIsNone(fit_bev_road_corridor(None, 640, 360))

    def test_bev_corridor_smoother_ema_and_hold(self):
        left_a = [(0.0, -2.0), (0.0, 26.0)]
        right_a = [(4.0, -2.0), (4.0, 26.0)]
        left_b = [(2.0, -2.0), (2.0, 26.0)]
        right_b = [(6.0, -2.0), (6.0, 26.0)]

        s = BEVRoadCorridorSmoother(alpha=0.18, hold_frames=8)

        # First frame passes through unchanged.
        out = s.update((left_a, right_a))
        self.assertEqual(out, (left_a, right_a))

        # EMA step: 0.18 * b + 0.82 * a on the lateral coord; fwd untouched.
        out = s.update((left_b, right_b))
        self.assertIsNotNone(out)
        out_l = np.asarray(out[0], dtype=np.float64)
        out_r = np.asarray(out[1], dtype=np.float64)
        self.assertAlmostEqual(out_l[0, 0], 0.18 * 2.0 + 0.82 * 0.0, places=5)
        self.assertAlmostEqual(out_r[0, 0], 0.18 * 6.0 + 0.82 * 4.0, places=5)
        self.assertAlmostEqual(out_l[0, 1], -2.0, places=5)
        self.assertAlmostEqual(out_r[1, 1], 26.0, places=5)
        held_l, held_r = out

        # Brief None frames hold the previous corridor (hold_frames = 8).
        for _ in range(8):
            held = s.update(None)
            self.assertIsNotNone(held)
            self.assertEqual(held, (held_l, held_r))
        # One frame beyond hold_frames the corridor drops.
        self.assertIsNone(s.update(None))

        # After the drop, a fresh fit is accepted directly.
        out = s.update((left_a, right_a))
        self.assertEqual(out, (left_a, right_a))

        # reset() cleanly forgets state.
        s.update((left_b, right_b))
        s.reset()
        self.assertIsNone(s.update(None))


if __name__ == "__main__":
    unittest.main()
