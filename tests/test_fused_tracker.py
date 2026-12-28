"""Unit tests for features/fused_tracker.py using Python stdlib unittest."""

import sys
import os

# Add repo root and src to path so we can import from features and src.features
# (fused_tracker itself imports `src.features.fuse_silver_labels`)
_REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

import unittest
import numpy as np

from features.fused_tracker import (
    FUSED_CLASSES,
    FUSED_ID_TO_NAME,
    FUSED_NAME_TO_ID,
    TrackerBoxesAdapter,
    fused_dets_to_tracker_boxes,
    fuse_and_pack_detections,
)


class TestTrackerBoxesAdapter(unittest.TestCase):
    """Tests for the numpy-backed adapter feeding Ultralytics BYTETracker."""

    def test_xywh_conversion_from_xyxy(self):
        """xywh stores (cx, cy, w, h) derived from the xyxy corners, as float32."""
        xyxy = [
            [10.0, 20.0, 30.0, 40.0],  # w=20, h=20 -> cx=20, cy=30
            [0.0, 0.0, 100.0, 50.0],   # w=100, h=50 -> cx=50, cy=25
        ]
        adapter = TrackerBoxesAdapter(
            np.asarray(xyxy, dtype=np.float32),
            np.array([0.9, 0.8], dtype=np.float32),
            np.array([0, 2], dtype=np.float32),
        )
        expected = np.array(
            [[20.0, 30.0, 20.0, 20.0], [50.0, 25.0, 100.0, 50.0]],
            dtype=np.float32,
        )
        self.assertTrue(np.allclose(adapter.xywh, expected, atol=1e-6))
        self.assertEqual(adapter.xywh.dtype, np.float32)
        self.assertTrue(np.allclose(adapter.xyxy, np.asarray(xyxy, dtype=np.float32)))

    def test_len_matches_detection_count(self):
        """len() equals the number of detections packed into the adapter."""
        xyxy = np.array(
            [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 40.0]],
            dtype=np.float32,
        )
        adapter = TrackerBoxesAdapter(
            xyxy,
            np.array([0.9, 0.5, 0.7], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.float32),
        )
        self.assertEqual(len(adapter), 3)

    def test_boolean_mask_indexing_filters_all_arrays_consistently(self):
        """adapter[mask] returns a new adapter whose xyxy/xywh/conf/cls are all masked."""
        xyxy = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 30.0, 30.0],
                [40.0, 40.0, 50.0, 50.0],
                [60.0, 60.0, 70.0, 80.0],
            ],
            dtype=np.float32,
        )
        conf = np.array([0.9, 0.4, 0.8, 0.2], dtype=np.float32)
        cls = np.array([0.0, 3.0, 6.0, 9.0], dtype=np.float32)
        adapter = TrackerBoxesAdapter(xyxy, conf, cls)

        mask = np.array([True, False, True, False])
        sub = adapter[mask]

        self.assertIsInstance(sub, TrackerBoxesAdapter)
        self.assertEqual(len(sub), 2)
        self.assertEqual(sub.xyxy.shape, (2, 4))
        self.assertEqual(sub.xywh.shape, (2, 4))
        self.assertEqual(sub.conf.shape, (2,))
        self.assertEqual(sub.cls.shape, (2,))
        self.assertTrue(np.allclose(sub.xyxy, xyxy[mask]))
        self.assertTrue(np.allclose(sub.conf, conf[mask]))
        self.assertTrue(np.allclose(sub.cls, cls[mask]))
        # xywh must be consistently recomputed for the surviving boxes
        self.assertTrue(np.allclose(sub.xywh, adapter.xywh[mask], atol=1e-6))
        # Spot-check center/size of the second surviving box [40, 40, 50, 50]
        self.assertTrue(np.allclose(sub.xywh[1], [45.0, 45.0, 10.0, 10.0]))

    def test_empty_initialization(self):
        """Empty input yields (0, 4) xyxy/xywh and (0,) conf/cls arrays."""
        adapter = TrackerBoxesAdapter(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
        self.assertEqual(len(adapter), 0)
        self.assertEqual(adapter.xyxy.shape, (0, 4))
        self.assertEqual(adapter.xywh.shape, (0, 4))
        self.assertEqual(adapter.conf.shape, (0,))
        self.assertEqual(adapter.cls.shape, (0,))

        # The list-input path collapses the same way
        adapter_lists = TrackerBoxesAdapter([], [], [])
        self.assertEqual(len(adapter_lists), 0)
        self.assertEqual(adapter_lists.xyxy.shape, (0, 4))
        self.assertEqual(adapter_lists.xywh.shape, (0, 4))


class TestFusedDetsToTrackerBoxes(unittest.TestCase):
    """Tests for fused detection dicts -> TrackerBoxesAdapter conversion."""

    def test_canonical_class_names_map_to_fused_ids(self):
        """person/auto_rickshaw/handcart/dog map to their FUSED_NAME_TO_ID slots."""
        expected_ids = {"person": 0, "auto_rickshaw": 6, "handcart": 7, "dog": 9}
        dets = [
            {"class": "person", "conf": 0.9, "xyxy": [10, 50, 40, 120]},
            {"class": "auto_rickshaw", "conf": 0.7, "xyxy": [100, 100, 200, 200]},
            {"class": "handcart", "conf": 0.6, "xyxy": [220, 150, 280, 210]},
            {"class": "dog", "conf": 0.5, "xyxy": [300, 300, 340, 350]},
        ]
        adapter = fused_dets_to_tracker_boxes(dets)

        self.assertEqual(len(adapter), 4)
        self.assertEqual(
            [int(c) for c in adapter.cls],
            [expected_ids[d["class"]] for d in dets],
        )
        self.assertTrue(
            np.allclose(
                adapter.conf,
                [0.9, 0.7, 0.6, 0.5],
                atol=1e-6,
            )
        )
        self.assertTrue(
            np.allclose(
                adapter.xyxy,
                np.array(
                    [[10, 50, 40, 120], [100, 100, 200, 200], [220, 150, 280, 210], [300, 300, 340, 350]],
                    dtype=np.float32,
                ),
            )
        )
        # Cross-check the hardcoded slots against the module-level mapping
        for name, idx in expected_ids.items():
            self.assertEqual(FUSED_NAME_TO_ID[name], idx)
            self.assertEqual(FUSED_CLASSES[idx], name)

    def test_drops_detections_with_top_edge_at_or_below_bottom_mask(self):
        """Detections whose y1 >= bottom_mask_y are suppressed; y1 < bottom_mask_y kept."""
        dets = [
            {"class": "person", "conf": 0.9, "xyxy": [10, 99, 40, 180]},   # kept: y1=99 < 100
            {"class": "person", "conf": 0.8, "xyxy": [50, 100, 80, 180]},  # dropped: y1=100 == mask
            {"class": "dog", "conf": 0.6, "xyxy": [200, 150, 240, 190]},   # dropped: y1=150 > mask
        ]
        adapter = fused_dets_to_tracker_boxes(dets, bottom_mask_y=100)
        self.assertEqual(len(adapter), 1)
        self.assertEqual(int(adapter.cls[0]), FUSED_NAME_TO_ID["person"])
        self.assertTrue(np.allclose(adapter.xyxy[0], [10, 99, 40, 180]))

    def test_drops_unknown_classes(self):
        """Classes outside FUSED_NAME_TO_ID (e.g. 'cat') are ignored."""
        dets = [
            {"class": "person", "conf": 0.9, "xyxy": [10, 50, 40, 120]},
            {"class": "cat", "conf": 0.95, "xyxy": [60, 60, 90, 90]},   # unknown -> dropped
            {"class": "truck", "conf": 0.7, "xyxy": [100, 100, 200, 200]},  # known COCO class kept
        ]
        adapter = fused_dets_to_tracker_boxes(dets)
        self.assertEqual(len(adapter), 2)
        self.assertEqual(
            [int(c) for c in adapter.cls],
            [FUSED_NAME_TO_ID["person"], FUSED_NAME_TO_ID["truck"]],
        )

    def test_empty_input_returns_empty_adapter(self):
        """No detections -> empty adapter with (0, 4)/(0,) shapes."""
        adapter = fused_dets_to_tracker_boxes([])
        self.assertEqual(len(adapter), 0)
        self.assertEqual(adapter.xyxy.shape, (0, 4))
        self.assertEqual(adapter.xywh.shape, (0, 4))
        self.assertEqual(adapter.conf.shape, (0,))
        self.assertEqual(adapter.cls.shape, (0,))

    def test_all_detections_filtered_returns_empty_adapter(self):
        """Input where every detection is unknown-class also collapses to an empty adapter."""
        dets = [{"class": "cat", "conf": 0.9, "xyxy": [0, 0, 10, 10]}]
        adapter = fused_dets_to_tracker_boxes(dets)
        self.assertEqual(len(adapter), 0)
        self.assertEqual(adapter.xyxy.shape, (0, 4))
        self.assertEqual(adapter.conf.shape, (0,))


class TestFuseAndPackDetections(unittest.TestCase):
    """Tests for the fuse + pack pipeline that feeds BYTETracker."""

    def test_auto_rickshaw_overrides_overlapping_truck(self):
        """A high-IoU yoloworld_x 'auto rickshaw' replaces the mislabeled yolo11x 'truck'."""
        y11x = [
            {"class": "truck", "conf": 0.60, "xyxy": [100, 100, 200, 200]},
            {"class": "person", "conf": 0.85, "xyxy": [10, 50, 40, 120]},
        ]
        world = [
            {"class": "auto rickshaw", "conf": 0.72, "xyxy": [102, 98, 198, 202]},
        ]
        fused, adapter = fuse_and_pack_detections(y11x, world)

        classes = [d["class"] for d in fused]
        self.assertNotIn("truck", classes)
        self.assertEqual(classes.count("auto_rickshaw"), 1)
        self.assertIn("person", classes)
        rick = next(d for d in fused if d["class"] == "auto_rickshaw")
        self.assertEqual(rick["source"], "yoloworld_x")
        self.assertTrue(rick["is_non_coco"])

        packed_ids = [int(c) for c in adapter.cls]
        self.assertIn(FUSED_NAME_TO_ID["auto_rickshaw"], packed_ids)
        self.assertNotIn(FUSED_NAME_TO_ID["truck"], packed_ids)
        self.assertIn(FUSED_NAME_TO_ID["person"], packed_ids)
        self.assertEqual(len(adapter), len(fused))

    def test_non_overlapping_yolo11x_motorcycle_preserved(self):
        """yolo11x detections far from any non-COCO box pass through unchanged."""
        y11x = [
            {"class": "motorcycle", "conf": 0.90, "xyxy": [400, 300, 460, 360]},
            {"class": "person", "conf": 0.80, "xyxy": [10, 50, 40, 120]},
        ]
        world = [
            {"class": "auto rickshaw", "conf": 0.70, "xyxy": [100, 100, 200, 200]},
        ]
        fused, adapter = fuse_and_pack_detections(y11x, world)

        classes = [d["class"] for d in fused]
        self.assertIn("motorcycle", classes)
        self.assertIn("person", classes)
        self.assertEqual(classes.count("auto_rickshaw"), 1)
        moto = next(d for d in fused if d["class"] == "motorcycle")
        self.assertEqual(moto["source"], "yolo11x")
        self.assertFalse(moto["is_non_coco"])
        self.assertTrue(np.allclose(moto["xyxy"], [400, 300, 460, 360]))
        packed_ids = [int(c) for c in adapter.cls]
        self.assertIn(FUSED_NAME_TO_ID["motorcycle"], packed_ids)
        self.assertEqual(len(adapter), len(fused))

    def test_low_confidence_non_coco_detections_suppressed(self):
        """World boxes below min_non_coco_conf never reach the fused stream."""
        y11x = [
            {"class": "person", "conf": 0.80, "xyxy": [10, 50, 40, 120]},
        ]
        world = [
            {"class": "dog", "conf": 0.10, "xyxy": [300, 300, 340, 350]},  # below threshold -> dropped
            {"class": "dog", "conf": 0.50, "xyxy": [500, 300, 540, 350]},  # above threshold -> kept
        ]
        fused, adapter = fuse_and_pack_detections(y11x, world, min_non_coco_conf=0.35)

        classes = [d["class"] for d in fused]
        self.assertEqual(classes.count("dog"), 1)
        self.assertIn("person", classes)
        kept_dog = next(d for d in fused if d["class"] == "dog")
        self.assertTrue(np.allclose(kept_dog["xyxy"], [500, 300, 540, 350]))

        packed_ids = [int(c) for c in adapter.cls]
        self.assertEqual(packed_ids.count(FUSED_NAME_TO_ID["dog"]), 1)
        self.assertIn(FUSED_NAME_TO_ID["person"], packed_ids)
        self.assertEqual(len(adapter), len(fused))


class TestFusedClassMaps(unittest.TestCase):
    """Bijection checks for FUSED_CLASSES / FUSED_NAME_TO_ID / FUSED_ID_TO_NAME."""

    def test_name_to_id_and_id_to_name_are_exact_bijections(self):
        """Every id maps back to the same name and vice versa; no duplicate names."""
        self.assertEqual(len(set(FUSED_CLASSES)), len(FUSED_CLASSES))
        self.assertEqual(len(FUSED_NAME_TO_ID), len(FUSED_CLASSES))
        self.assertEqual(len(FUSED_ID_TO_NAME), len(FUSED_CLASSES))
        for idx, name in FUSED_ID_TO_NAME.items():
            self.assertEqual(FUSED_NAME_TO_ID[name], idx)
        for name, idx in FUSED_NAME_TO_ID.items():
            self.assertEqual(FUSED_ID_TO_NAME[idx], name)
        for idx, name in enumerate(FUSED_CLASSES):
            self.assertEqual(FUSED_ID_TO_NAME[idx], name)
            self.assertEqual(FUSED_NAME_TO_ID[name], idx)


if __name__ == "__main__":
    unittest.main()
