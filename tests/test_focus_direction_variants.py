"""Unit tests for evaluation/compare_focus_direction_variants.py (stdlib unittest, CPU only)."""

import sys
import os
import unittest
from types import SimpleNamespace

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np

from src.evaluation.compare_focus_direction_variants import (
    build_attention_gate_mask,
    dominant_bin,
    fuse_gated_residual,
    interpolate_cached_maps,
    pick_residual_source,
    smooth_residual_map,
)
from src.features.traffic_dynamics import EMAAttentionSmoother


def _flat_map(h=20, w=30, value=1.0):
    return np.full((h, w), value, dtype=np.float32)


class TestInterpolateCachedMaps(unittest.TestCase):
    def setUp(self):
        self.maps = np.stack([
            np.zeros((4, 4), dtype=np.float32),
            np.ones((4, 4), dtype=np.float32),
            np.full((4, 4), 2.0, dtype=np.float32),
        ])
        self.frames = np.array([30, 36, 119], dtype=np.int64)

    def test_clamp_below_first_keyframe(self):
        out = interpolate_cached_maps(self.maps, self.frames, 0)
        np.testing.assert_allclose(out, self.maps[0])

    def test_clamp_above_last_keyframe(self):
        out = interpolate_cached_maps(self.maps, self.frames, 500)
        np.testing.assert_allclose(out, self.maps[-1])

    def test_exact_keyframe(self):
        out = interpolate_cached_maps(self.maps, self.frames, 36)
        np.testing.assert_allclose(out, self.maps[1])

    def test_midpoint_blend(self):
        out = interpolate_cached_maps(self.maps, self.frames, 33)
        np.testing.assert_allclose(out, np.full((4, 4), 0.5))

    def test_no_future_leak(self):
        """A frame before keyframe k must not receive any weight from maps[k]."""
        out = interpolate_cached_maps(self.maps, self.frames, 31)
        # Between maps[0] (0.0) and maps[1] (1.0) only; maps[2] (2.0) untouched.
        self.assertLess(out.max(), 1.0)


class TestBuildAttentionGateMask(unittest.TestCase):
    def test_included_box_and_padding(self):
        items = [{"xyxy": [10.0, 10.0, 20.0, 20.0], "salience": 1.0, "motion_tag": "approaching"}]
        mask = build_attention_gate_mask(items, 40, 40, ref_w=40, ref_h=40, pad_frac=0.0)
        self.assertEqual(mask.sum(), 11 * 11)  # inclusive [10..20] both axes
        self.assertEqual(mask[15, 15], 1.0)
        self.assertEqual(mask[0, 0], 0.0)

    def test_low_salience_excluded(self):
        items = [{"xyxy": [10.0, 10.0, 20.0, 20.0], "salience": 0.3, "motion_tag": "approaching"}]
        mask = build_attention_gate_mask(items, 40, 40, ref_w=40, ref_h=40)
        self.assertEqual(mask.sum(), 0.0)

    def test_non_contributing_tag_excluded(self):
        for tag in ("stationary", "receding"):
            items = [{"xyxy": [10.0, 10.0, 20.0, 20.0], "salience": 1.5, "motion_tag": tag}]
            mask = build_attention_gate_mask(items, 40, 40, ref_w=40, ref_h=40)
            self.assertEqual(mask.sum(), 0.0, msg=tag)

    def test_empty_items_all_zero(self):
        mask = build_attention_gate_mask([], 40, 40, ref_w=40, ref_h=40)
        self.assertEqual(mask.sum(), 0.0)
        self.assertEqual(mask.shape, (40, 40))

    def test_rescale_ref_to_target(self):
        items = [{"xyxy": [5.0, 5.0, 15.0, 15.0], "salience": 1.0, "motion_tag": "crossing_in"}]
        # ref 20x20 -> target 40x40 (2x); box [5..15] -> [10..30]
        mask = build_attention_gate_mask(items, 40, 40, ref_w=20, ref_h=20, pad_frac=0.0)
        self.assertEqual(mask[12, 12], 1.0)
        self.assertEqual(mask[8, 12], 0.0)
        self.assertEqual(mask.sum(), 21 * 21)

    def test_pad_dilates_box(self):
        items = [{"xyxy": [10.0, 10.0, 20.0, 20.0], "salience": 1.0, "motion_tag": "parallel"}]
        m0 = build_attention_gate_mask(items, 40, 40, ref_w=40, ref_h=40, pad_frac=0.0)
        m1 = build_attention_gate_mask(items, 40, 40, ref_w=40, ref_h=40, pad_frac=0.5)
        self.assertGreater(m1.sum(), m0.sum())
        self.assertEqual(m1[5, 15], 1.0)  # 0.5 * 10px pad reaches y=5


class TestDominantBin(unittest.TestCase):
    def test_bottom_right_dominant(self):
        m = np.zeros((30, 30), dtype=np.float32)
        m[20:30, 20:30] = 1.0
        self.assertEqual(dominant_bin(m), (2, 2))

    def test_top_left_dominant(self):
        m = np.zeros((30, 30), dtype=np.float32)
        m[0:10, 0:10] = 1.0
        self.assertEqual(dominant_bin(m), (0, 0))

    def test_uniform_flat_argmax_valid_bin(self):
        # Uniform map: bin sums differ only by slice size (20 rows / 3 ->
        # rows of 6/7/7), so the middle row wins; just assert a valid bin.
        self.assertIn(dominant_bin(_flat_map()), [(r, c) for r in range(3) for c in range(3)])


class TestFuseGatedResidual(unittest.TestCase):
    def setUp(self):
        self.base = _flat_map(20, 30)
        self.base /= self.base.sum()
        self.res = np.zeros((20, 30), dtype=np.float32)
        self.res[10:15, 20:25] = 5.0  # strong patch, well above min_peak_residual

    def test_empty_gate_returns_base_unchanged(self):
        gate = np.zeros((20, 30), dtype=np.float32)
        fused, info = fuse_gated_residual(self.base, self.res, gate)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])
        self.assertEqual(info["effective_weight"], 0.0)

    def test_zero_residual_never_normalized_to_full_weight(self):
        gate = np.ones((20, 30), dtype=np.float32)
        fused, info = fuse_gated_residual(self.base, np.zeros((20, 30), dtype=np.float32), gate)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])

    def test_weak_peak_below_threshold_returns_base(self):
        gate = np.ones((20, 30), dtype=np.float32)
        weak = np.full((20, 30), 0.2, dtype=np.float32)  # peak 0.2 < 0.5 default
        fused, info = fuse_gated_residual(self.base, weak, gate)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])
        self.assertGreater(info["residual_energy_eligible"], 0.0)  # energy exists but is weak

    def test_low_inlier_ratio_returns_base(self):
        gate = np.ones((20, 30), dtype=np.float32)
        fused, info = fuse_gated_residual(self.base, self.res, gate, inlier_ratio=0.1)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])

    def test_full_gate_blocks_all_residual(self):
        """Box mask covering the whole frame -> eligible region empty -> base only."""
        gate = np.zeros((20, 30), dtype=np.float32)  # 1 - full box mask
        fused, info = fuse_gated_residual(self.base, self.res, gate)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])

    def test_strong_residual_applied_and_normalized(self):
        gate = np.ones((20, 30), dtype=np.float32)
        fused, info = fuse_gated_residual(self.base, self.res, gate, motion_weight=0.35)
        self.assertTrue(info["applied"])
        self.assertAlmostEqual(info["effective_weight"], 0.35)
        self.assertAlmostEqual(float(fused.sum()), 1.0, places=5)
        self.assertFalse(np.allclose(fused, self.base))
        # Residual mass concentrates the fused map toward the patch region.
        self.assertGreater(fused[10:15, 20:25].sum(), self.base[10:15, 20:25].sum())

    def test_residual_in_boxes_excluded(self):
        """Gate = unexplained region: residual inside the (inverted) boxes is dropped."""
        box = np.zeros((20, 30), dtype=np.float32)
        box[10:15, 20:25] = 1.0  # contributing track box exactly on the patch
        eligible = 1.0 - box
        # Residual entirely inside boxes -> eligible residual is zero -> base only.
        fused, info = fuse_gated_residual(self.base, self.res, eligible)
        np.testing.assert_allclose(fused, self.base, atol=1e-6)
        self.assertFalse(info["applied"])
        self.assertEqual(info["residual_energy_in_boxes"], float(self.res.sum()))

    def test_confidence_scales_weight(self):
        gate = np.ones((20, 30), dtype=np.float32)
        _, info = fuse_gated_residual(self.base, self.res, gate, motion_weight=0.35, confidence=0.5)
        self.assertAlmostEqual(info["effective_weight"], 0.175)

    def test_explained_energy_reduces_remaining_weight(self):
        gate = np.ones_like(self.res)
        gate[:, :23] = 0.0  # excludes three of five residual columns
        _, info = fuse_gated_residual(self.base, self.res, gate)
        self.assertAlmostEqual(info["effective_weight"], 0.35 * 2 / 5)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            fuse_gated_residual(self.base, self.res, np.ones((10, 10), dtype=np.float32))


class TestPickResidualSource(unittest.TestCase):
    def _est(self, flag, inlier):
        flow = np.zeros((4, 4, 2), dtype=np.float32)
        flow[..., 0] = 3.0
        flow[..., 1] = 4.0  # magnitude 5.0 everywhere
        epi = np.full((4, 4), 2.0, dtype=np.float32)
        return SimpleNamespace(disturbance_flag=flag, inlier_ratio=inlier,
                               residual_flow=flow, epipolar_residual=epi)

    def test_head_turn_reliable_uses_homography_residual_magnitude(self):
        out = pick_residual_source(self._est("head_turn", 0.8))
        np.testing.assert_allclose(out, np.full((4, 4), 5.0))

    def test_head_turn_unreliable_uses_epipolar(self):
        out = pick_residual_source(self._est("head_turn", 0.2))
        np.testing.assert_allclose(out, np.full((4, 4), 2.0))

    def test_steady_uses_epipolar(self):
        out = pick_residual_source(self._est("steady", 1.0))
        np.testing.assert_allclose(out, np.full((4, 4), 2.0))


class TestSmoothResidualMap(unittest.TestCase):
    def test_shape_and_nonnegative(self):
        res = np.random.RandomState(0).rand(480, 640).astype(np.float32)
        out = smooth_residual_map(res, 540, 960)
        self.assertEqual(out.shape, (540, 960))
        self.assertTrue(np.all(out >= 0.0))


class TestEMAIndependence(unittest.TestCase):
    def test_same_input_same_state(self):
        a = EMAAttentionSmoother(alpha=0.35)
        b = EMAAttentionSmoother(alpha=0.35)
        x = _flat_map(20, 30)
        x[5, 5] += 10.0
        sa = a.update(x)
        sb = b.update(x)
        np.testing.assert_allclose(sa, sb)
        self.assertAlmostEqual(float(sa.sum()), 1.0, places=5)

    def test_independent_states_diverge(self):
        a = EMAAttentionSmoother(alpha=0.35)
        b = EMAAttentionSmoother(alpha=0.35)
        x1 = _flat_map(20, 30); x1[3, 3] += 10.0
        x2 = _flat_map(20, 30); x2[15, 25] += 10.0
        sa = a.update(x1)
        sb = b.update(x2)
        self.assertFalse(np.allclose(sa, sb))
        # Smoother state is private per instance (no shared reference)
        a.update(x2)
        np.testing.assert_allclose(sb, b._state)
        self.assertFalse(np.allclose(a._state, b._state))

    def test_invalid_alpha_raises(self):
        with self.assertRaises(ValueError):
            EMAAttentionSmoother(alpha=0.0)
        with self.assertRaises(ValueError):
            EMAAttentionSmoother(alpha=1.5)


if __name__ == "__main__":
    unittest.main()