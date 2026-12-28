"""Unit tests for fuse_silver_labels module."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__))))

from src.features.fuse_silver_labels import box_iou, canonicalize_label, fuse_frame_detections


class TestFuseSilverLabels(unittest.TestCase):
    def test_canonicalize_synonyms(self):
        self.assertEqual(canonicalize_label("tuk tuk"), "auto_rickshaw")
        self.assertEqual(canonicalize_label("auto rickshaw"), "auto_rickshaw")
        self.assertEqual(canonicalize_label("e-rickshaw"), "auto_rickshaw")
        self.assertEqual(canonicalize_label("pedestrian"), "person")
        self.assertEqual(canonicalize_label("cyclist"), "bicycle")
        self.assertEqual(canonicalize_label("scooter"), "motorcycle")
        self.assertEqual(canonicalize_label("bus"), "bus")

    def test_box_iou(self):
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(box_iou([0, 0, 10, 10], [5, 0, 15, 10]), 50.0 / 150.0, places=4)

    def test_fuse_overrides_mislabeled_truck_and_dedups_world(self):
        y11x = [
            {"class": "truck", "conf": 0.60, "xyxy": [100, 100, 200, 200]},
            {"class": "person", "conf": 0.85, "xyxy": [10, 50, 40, 120]},
        ]
        world = [
            {"class": "tuk tuk", "conf": 0.72, "xyxy": [102, 98, 198, 202]},
            {"class": "auto rickshaw", "conf": 0.55, "xyxy": [101, 101, 199, 199]},
            {"class": "dog", "conf": 0.40, "xyxy": [300, 300, 340, 350]},
            {"class": "car", "conf": 0.90, "xyxy": [200, 200, 300, 300]},  # ignored from world
        ]
        fused = fuse_frame_detections(y11x, world)
        classes = [d["class"] for d in fused]
        self.assertEqual(classes.count("auto_rickshaw"), 1)
        self.assertNotIn("truck", classes)
        self.assertIn("person", classes)
        self.assertIn("dog", classes)
        self.assertNotIn("car", classes)


if __name__ == "__main__":
    unittest.main()
