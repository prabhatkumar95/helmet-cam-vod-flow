"""Unit tests for evaluation/direction_metrics.py using Python stdlib unittest."""

import sys
import os

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import unittest
import numpy as np

from src.evaluation.direction_metrics import (
    normalize_distribution,
    make_center_gaussian,
    center_of_mass,
    com_distance_pct_diag,
    grid_distribution,
    point_to_grid_cell,
    topk_direction_hit,
    pearson_cc,
    similarity_sim,
    kl_divergence,
    fuse_attention_with_motion,
    direction_summary,
)


class TestNormalizeDistribution(unittest.TestCase):
    """Tests for normalize_distribution function."""

    def test_nonnegative_output_sums_to_one(self):
        """Non-negative input normalizes to a distribution summing to 1.0."""
        hm = np.array([[1.0, 2.0, 3.0], [4.0, 0.0, 5.0]], dtype=np.float32)
        out = normalize_distribution(hm)
        self.assertTrue(np.all(out >= 0.0))
        self.assertAlmostEqual(float(out.sum()), 1.0, places=6)

    def test_all_zero_input_returns_uniform(self):
        """All-zero input falls back to a uniform distribution summing to 1.0."""
        hm = np.zeros((90, 160), dtype=np.float32)
        out = normalize_distribution(hm)
        self.assertEqual(out.shape, (90, 160))
        expected = 1.0 / (90 * 160)
        self.assertTrue(np.allclose(out, expected, atol=1e-8))
        self.assertAlmostEqual(float(out.sum()), 1.0, places=6)


class TestMakeCenterGaussian(unittest.TestCase):
    """Tests for make_center_gaussian function."""

    def test_sums_to_one(self):
        """Gaussian prior is a normalized distribution."""
        g = make_center_gaussian(90, 160)
        self.assertEqual(g.shape, (90, 160))
        self.assertAlmostEqual(float(g.sum()), 1.0, places=6)

    def test_peak_near_center(self):
        """Peak of the Gaussian sits at the image center (~x=80, ~y=45)."""
        g = make_center_gaussian(90, 160)
        row, col = np.unravel_index(int(np.argmax(g)), g.shape)
        # Center is (cx, cy) = ((w-1)/2, (h-1)/2) = (79.5, 44.5)
        self.assertLessEqual(abs(col - 79.5), 1.0)
        self.assertLessEqual(abs(row - 44.5), 1.0)


class TestCenterOfMass(unittest.TestCase):
    """Tests for center_of_mass and com_distance_pct_diag functions."""

    def test_point_mass_exact_coordinates(self):
        """Point-mass heatmap returns its exact (x, y) center of mass."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[30, 100] = 1.0  # pixel (x=100, y=30)
        mx, my = center_of_mass(hm)
        self.assertAlmostEqual(mx, 100.0, places=4)
        self.assertAlmostEqual(my, 30.0, places=4)

    def test_com_distance_to_itself_is_zero(self):
        """Distance from the center of mass to itself is exactly 0.0% of the diagonal."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[30, 100] = 1.0
        err = com_distance_pct_diag(hm, (100.0, 30.0))
        self.assertAlmostEqual(err, 0.0, places=9)


class TestGridDistribution(unittest.TestCase):
    """Tests for grid_distribution and point_to_grid_cell functions."""

    def test_sums_to_one(self):
        """Coarse 3x3 grid of a random heatmap sums to 1.0."""
        rng = np.random.default_rng(0)
        hm = rng.random((90, 160)).astype(np.float32)
        grid = grid_distribution(hm, rows=3, cols=3)
        self.assertEqual(grid.shape, (3, 3))
        self.assertAlmostEqual(float(grid.sum()), 1.0, places=6)

    def test_point_mass_lands_in_expected_cell(self):
        """A center point mass puts all probability in grid cell (1, 1)."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[45, 80] = 1.0
        grid = grid_distribution(hm, rows=3, cols=3)
        self.assertAlmostEqual(float(grid[1, 1]), 1.0, places=6)
        self.assertAlmostEqual(float(grid.sum()), 1.0, places=6)

    def test_point_to_grid_cell_corners_and_center(self):
        """Corners map to extreme cells and the center maps to (1, 1)."""
        self.assertEqual(point_to_grid_cell((0, 0), 90, 160), (0, 0))
        self.assertEqual(point_to_grid_cell((159, 89), 90, 160), (2, 2))
        self.assertEqual(point_to_grid_cell((80, 45), 90, 160), (1, 1))


class TestTopKDirectionHit(unittest.TestCase):
    """Tests for topk_direction_hit function."""

    def test_hit_when_target_in_top1(self):
        """Target cell is a hit when the heatmap mass sits in that same cell."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[45, 80] = 1.0  # center cell (1, 1)
        self.assertTrue(topk_direction_hit(hm, (80.0, 45.0), k=1))
        self.assertTrue(topk_direction_hit(hm, (80.0, 45.0), k=2))

    def test_miss_when_mass_in_opposite_corner(self):
        """Target cell is a miss when all mass is in the far (top) corners."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[10, 10] = 1.0    # top-left corner -> cell (0, 0)
        hm[10, 150] = 1.0   # top-right corner -> cell (0, 2)
        target = (130.0, 80.0)  # bottom-right cell (2, 2), holds no mass
        self.assertFalse(topk_direction_hit(hm, target, k=1))
        self.assertFalse(topk_direction_hit(hm, target, k=2))


class TestSimilarityMetrics(unittest.TestCase):
    """Tests for pearson_cc, similarity_sim and kl_divergence on identical maps."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.a = rng.random((30, 40)).astype(np.float32)

    def test_pearson_cc_identical_is_one(self):
        """Identical maps have Pearson correlation of 1.0."""
        self.assertAlmostEqual(pearson_cc(self.a, self.a), 1.0, places=5)

    def test_similarity_sim_identical_is_one(self):
        """Identical maps have histogram-intersection similarity of 1.0."""
        self.assertAlmostEqual(similarity_sim(self.a, self.a), 1.0, places=6)

    def test_kl_divergence_identical_is_zero(self):
        """Identical maps have KL divergence of ~0.0."""
        kl = kl_divergence(self.a, self.a)
        self.assertLessEqual(abs(kl), 1e-6)


class TestFuseAttentionWithMotion(unittest.TestCase):
    """Tests for fuse_attention_with_motion function."""

    def test_output_sums_to_one(self):
        """Fused output is a valid distribution (non-negative, sums to 1.0)."""
        rng = np.random.default_rng(7)
        att = rng.random((90, 160)).astype(np.float32)
        mot = rng.random((90, 160)).astype(np.float32)
        fused = fuse_attention_with_motion(att, mot, motion_weight=0.35)
        self.assertEqual(fused.shape, (90, 160))
        self.assertTrue(np.all(fused >= 0.0))
        self.assertAlmostEqual(float(fused.sum()), 1.0, places=6)

    def test_zero_confidence_returns_pure_attention(self):
        """confidence_multiplier=0.0 disables motion, yielding pure normalized attention."""
        rng = np.random.default_rng(7)
        att = rng.random((90, 160)).astype(np.float32)
        mot = rng.random((90, 160)).astype(np.float32)
        fused = fuse_attention_with_motion(
            att, mot, motion_weight=0.35, confidence_multiplier=0.0
        )
        expected = normalize_distribution(att)
        self.assertTrue(np.allclose(fused, expected, atol=1e-6))
        self.assertAlmostEqual(float(fused.sum()), 1.0, places=6)


class TestDirectionSummary(unittest.TestCase):
    """Tests for direction_summary function."""

    def test_summary_keys_and_hit_case(self):
        """Summary has the required keys and reports a hit when target matches the mass."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[45, 80] = 1.0
        summary = direction_summary(hm, (80.0, 45.0))
        self.assertEqual(
            set(summary.keys()),
            {"com_xy", "com_error_pct_diag", "top1_hit_3x3", "top2_hit_3x3"},
        )
        self.assertEqual(summary["com_xy"], [80.0, 45.0])
        self.assertAlmostEqual(summary["com_error_pct_diag"], 0.0, places=6)
        self.assertIsInstance(summary["top1_hit_3x3"], bool)
        self.assertIsInstance(summary["top2_hit_3x3"], bool)
        self.assertTrue(summary["top1_hit_3x3"])
        self.assertTrue(summary["top2_hit_3x3"])

    def test_summary_miss_case(self):
        """Top-1 is a miss and com error is positive when mass is far from the target."""
        hm = np.zeros((90, 160), dtype=np.float32)
        hm[10, 10] = 1.0  # mass in the top-left corner
        summary = direction_summary(hm, (130.0, 80.0))  # target in bottom-right cell
        self.assertFalse(summary["top1_hit_3x3"])
        self.assertGreater(summary["com_error_pct_diag"], 0.0)


if __name__ == "__main__":
    unittest.main()
