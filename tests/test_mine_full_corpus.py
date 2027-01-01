"""
Unit tests for mine_full_corpus.py functions.
"""
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from src.features.mine_full_corpus import (
    resolve_raw_video_path,
    analyze_pyrlk_pair,
    select_stage2_candidates,
)


class TestResolveRawVideoPath(unittest.TestCase):
    """Tests for resolve_raw_video_path function."""

    def test_returns_existing_path_untouched(self):
        """Returns existing path as-is without modification."""
        existing_path = Path("/media/prabhat-kumar/Data/rides/2024-01-01/video.mp4")
        self.assertEqual(resolve_raw_video_path(str(existing_path)), existing_path)

    def test_handles_nonexistent_media_path_gracefully(self):
        """
        Handles a non-existent /media/prabhat-kumar/Data/... path gracefully
        without crashing, returning a Path object.
        """
        nonexistent_path = "/media/prabhat-kumar/Data/rides/2024-01-01/video.mp4"
        result = resolve_raw_video_path(nonexistent_path)
        self.assertIsInstance(result, Path)
        # Should return the original Path since it doesn't exist and isn't remappable
        self.assertEqual(str(result), nonexistent_path)


class TestAnalyzePyrlkPair(unittest.TestCase):
    """Tests for analyze_pyrlk_pair function."""

    def _create_textured_synthetic_image(self, seed_value: int, width: int = 640, height: int = 480) -> np.ndarray:
        """Create a textured synthetic grayscale image with random noise smoothed."""
        np.random.seed(seed_value)
        img = np.random.randint(0, 256, (height, width), dtype=np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        return img

    def _create_shifted_pair(self, base_img: np.ndarray, dx: int = 6, dy: int = -2) -> tuple:
        """Create a pair of images where gray2 is shifted by (dx, dy) relative to gray1."""
        gray1 = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY) if len(base_img.shape) == 3 else base_img
        gray2 = gray1.copy()
        
        # Apply shift
        gray2_shifted = cv2.warpAffine(
            gray2,
            np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32),
            (gray2.shape[1], gray2.shape[0])
        )
        return gray1.astype(np.uint8), gray2_shifted.astype(np.uint8)

    def test_textured_pair_with_shift_returns_correct_pan_tilt(self):
        """
        On two textured synthetic grayscale images shifted by (dx=+6, dy=-2),
        verifies it returns a dict with pan_px close to 6.0, tilt_px close to -2.0,
        h_inl > 0.85, and flag == 'steady'.
        """
        # Create textured synthetic images
        base_img = self._create_textured_synthetic_image(seed_value=42)
        gray1, gray2 = self._create_shifted_pair(base_img, dx=6, dy=-2)
        
        # Create a simple ego mask (white mask)
        ego_mask = np.ones((gray1.shape[0], gray1.shape[1]), dtype=np.uint8)
        
        # Run analysis
        result = analyze_pyrlk_pair(gray1, gray2, ego_mask)
        
        self.assertIsNotNone(result, "Function should return a dict for valid input")
        
        # Verify pan_px is close to 6.0 (allowing some tolerance for numerical precision)
        self.assertAlmostEqual(result["pan_px"], 6.0, delta=1.0,
                              msg=f"pan_px should be close to 6.0, got {result['pan_px']}")
        
        # Verify tilt_px is close to -2.0
        self.assertAlmostEqual(result["tilt_px"], -2.0, delta=1.0,
                              msg=f"tilt_px should be close to -2.0, got {result['tilt_px']}")
        
        # Verify h_inl > 0.85
        self.assertGreater(result["h_inl"], 0.85,
                          msg=f"h_inl should be > 0.85, got {result['h_inl']}")
        
        # Verify flag is 'steady'
        self.assertEqual(result["flag"], "steady",
                        msg=f"flag should be 'steady', got {result['flag']}")

    def test_prev_tilt_px_suppresses_steady_pitch_shake_false_alarm(self):
        """
        Synthetic steady downward-pitched shift: each consecutive pair shows
        ~14 px tilt (constant pitch velocity -> tilt_jerk ~ 0 px).

        - prev_tilt_px=None  -> raw abs(tilt) >= 10 px -> 'severe_shake_or_bump'
        - prev_tilt_px given -> temporal jerk ~ 0 px   -> 'steady' (alarm suppressed)
        """
        base_img = self._create_textured_synthetic_image(seed_value=7)
        dy = 14  # steady pitch: identical ~14 px vertical shift on every pair_step interval

        # g0 -> g1 -> g2 with constant per-interval vertical shift
        g0, g1 = self._create_shifted_pair(base_img, dx=0, dy=dy)
        _, g2 = self._create_shifted_pair(base_img, dx=0, dy=2 * dy)

        ego_mask = np.ones((g0.shape[0], g0.shape[1]), dtype=np.uint8)

        # First pair: raw |tilt| ~ 14 px exceeds tilt_thresh=10 -> false bump alarm
        res_no_prev = analyze_pyrlk_pair(g0, g1, ego_mask, prev_tilt_px=None)
        self.assertIsNotNone(res_no_prev)
        self.assertAlmostEqual(res_no_prev["tilt_px"], float(dy), delta=1.5,
                               msg=f"tilt_px should be ~{dy} px, got {res_no_prev['tilt_px']}")
        self.assertEqual(res_no_prev["flag"], "severe_shake_or_bump",
                         msg=f"prev_tilt_px=None should flag 'severe_shake_or_bump', got {res_no_prev['flag']}")

        # Second pair with previous tilt supplied: jerk |tilt_t - tilt_{{t-1}}| ~ 0 -> steady
        res_prev = analyze_pyrlk_pair(g1, g2, ego_mask, prev_tilt_px=res_no_prev["tilt_px"])
        self.assertIsNotNone(res_prev)
        self.assertAlmostEqual(res_prev["tilt_px"], float(dy), delta=1.5,
                               msg=f"tilt_px should be ~{dy} px, got {res_prev['tilt_px']}")
        self.assertLess(abs(res_prev["tilt_px"] - res_no_prev["tilt_px"]), 1.5,
                        msg="consecutive tilts should be nearly identical (tilt_jerk ~ 0)")
        self.assertEqual(res_prev["flag"], "steady",
                         msg=f"prev_tilt_px should suppress the shake flag, got {res_prev['flag']}")

    def test_blank_zero_image_returns_none(self):
        """On a blank all-zero image, returns None cleanly without throwing."""
        # Create blank all-zero images
        gray1 = np.zeros((480, 640), dtype=np.uint8)
        gray2 = np.zeros((480, 640), dtype=np.uint8)
        
        # Create ego mask
        ego_mask = np.zeros((480, 640), dtype=np.uint8)
        
        # Run analysis - should return None without throwing
        result = analyze_pyrlk_pair(gray1, gray2, ego_mask)
        self.assertIsNone(result, "Should return None for blank all-zero images")


class TestSelectStage2Candidates(unittest.TestCase):
    """Tests for select_stage2_candidates function."""

    def _create_synthetic_dataframe(self):
        """Create a synthetic pandas DataFrame covering all required scenarios."""
        data = {
            "video_name": [
                "clip_steady_1", "clip_steady_2", "clip_head_turn_1",
                "clip_shake_1", "clip_night_1", "clip_dense_1",
                "clip_parked_low_traffic", "clip_open_failed"
            ],
            "split": ["train", "train", "train", "train", "train", "train", "val", "val"],
            "ride_date": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01",
                         "2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "light_cond": ["day", "night", "day", "day", "night", "mixed", "day", "day"],
            "avg_brightness": [50.0, 20.0, 55.0, 60.0, 25.0, 40.0, 52.0, 48.0],
            "avg_movement": [3.5, 4.0, 5.0, 6.0, 5.5, 7.0, 1.0, 8.0],
            "avg_traffic": [5.0, 4.0, 6.0, 7.0, 8.0, 9.0, 0.1, 10.0],
            "duration_sec": [120.0, 150.0, 180.0, 200.0, 220.0, 250.0, 100.0, 300.0],
            "status": ["ok", "ok", "ok", "ok", "ok", "ok", "ok", "open_failed"],
            "steady_frac": [0.85, 0.80, 0.70, 0.65, 0.90, 0.88, 0.85, 0.80],
            "head_turn_frac": [0.05, 0.02, 0.30, 0.15, 0.01, 0.25, 0.05, 0.20],
            "shake_bump_frac": [0.02, 0.01, 0.05, 0.40, 0.03, 0.35, 0.01, 0.30],
            "f_inl_mean": [0.92, 0.88, 0.85, 0.82, 0.90, 0.86, 0.85, 0.80],
            "h_inl_mean": [0.92, 0.88, 0.85, 0.82, 0.90, 0.86, 0.85, 0.80],
            "epi_p90_mean": [0.45, 0.40, 0.50, 0.55, 0.42, 0.60, 0.35, 0.48],
            "pan_p90": [2.0, 2.5, 3.0, 3.5, 2.8, 4.0, 1.5, 4.5],
            "tilt_p90": [1.5, 1.8, 2.0, 2.2, 1.9, 2.5, 1.0, 2.3],
            "roll_p90": [1.2, 1.4, 1.6, 1.8, 1.5, 2.0, 0.8, 1.7],
        }
        return pd.DataFrame(data)

    def test_returns_all_five_slice_keys(self):
        """Verifies that select_stage2_candidates returns all 5 slice keys."""
        df = self._create_synthetic_dataframe()
        result = select_stage2_candidates(df, per_slice=10)
        
        expected_keys = [
            "steady_day",
            "head_turn_day_or_any",
            "shake_or_bump",
            "night_glare_traffic",
            "dense_mixed_traffic",
        ]
        
        self.assertEqual(set(result.keys()), set(expected_keys),
                        f"Expected all 5 slice keys, got {list(result.keys())}")

    def test_parked_row_excluded_low_traffic(self):
        """
        Verifies that a row with low avg_traffic (0.1) is excluded from candidates.
        """
        df = self._create_synthetic_dataframe()
        
        # Check that the parked row with avg_traffic=0.1 is not in any slice
        result = select_stage2_candidates(df, per_slice=10)
        
        parked_names = ["clip_parked_low_traffic"]
        all_selected_names = []
        for slice_name, candidates in result.items():
            all_selected_names.extend([c["video_name"] for c in candidates])
        
        for name in parked_names:
            self.assertNotIn(name, all_selected_names,
                            f"Parked clip '{name}' should be excluded due to low traffic")

    def test_non_ok_row_excluded(self):
        """
        Verifies that a row with status='open_failed' is excluded from candidates.
        """
        df = self._create_synthetic_dataframe()
        
        result = select_stage2_candidates(df, per_slice=10)
        
        failed_names = ["clip_open_failed"]
        all_selected_names = []
        for slice_name, candidates in result.items():
            all_selected_names.extend([c["video_name"] for c in candidates])
        
        for name in failed_names:
            self.assertNotIn(name, all_selected_names,
                            f"Failed clip '{name}' should be excluded due to status")

    def test_clips_not_duplicated_across_slices(self):
        """Verifies that clips are not duplicated across slices."""
        df = self._create_synthetic_dataframe()
        result = select_stage2_candidates(df, per_slice=10)
        
        # Collect all selected video names
        all_selected_names = []
        for slice_name, candidates in result.items():
            for c in candidates:
                all_selected_names.append(c["video_name"])
        
        # Check for duplicates
        self.assertEqual(len(all_selected_names), len(set(all_selected_names)),
                        "Clips should not be duplicated across slices")


if __name__ == "__main__":
    unittest.main()
