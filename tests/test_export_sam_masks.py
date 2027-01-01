"""Pure-CPU unit tests for src.training.export_sam_masks."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.features.fused_tracker import FUSED_ID_TO_NAME
from src.training.export_sam_masks import (
    coco_categories,
    is_ego_speedo_box,
    parse_yolo_det_label,
    polygon_area,
    polygon_to_coco_annotation,
    polygon_to_yolo_seg_line,
    simplify_polygon,
    write_seg_dataset_yaml,
)


class TestExportSamMasks(unittest.TestCase):
    def test_ego_speedo_filter(self):
        # Wide bottom-touching speedometer box in 640x360 frame -> filtered
        self.assertTrue(is_ego_speedo_box((120, 260, 520, 358), 640, 360))
        # Normal foreground auto_rickshaw higher up -> kept
        self.assertFalse(is_ego_speedo_box((200, 80, 360, 240), 640, 360))
        # Narrow bottom-touching scooter wheel -> kept
        self.assertFalse(is_ego_speedo_box((400, 240, 490, 358), 640, 360))

    def test_parse_yolo_det_label_filters_speedo(self):
        with tempfile.TemporaryDirectory() as tmp:
            lbl = Path(tmp) / "f.txt"
            lbl.write_text(
                "6 0.500000 0.500000 0.200000 0.300000\n"
                "3 0.500000 0.860000 0.600000 0.270000\n",
                encoding="utf-8",
            )
            kept = parse_yolo_det_label(lbl, 640, 360, filter_ego_speedo=True)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0][0], 6)
            unfiltered = parse_yolo_det_label(lbl, 640, 360, filter_ego_speedo=False)
            self.assertEqual(len(unfiltered), 2)

    def test_simplify_and_area(self):
        square = np.array([[10, 10], [110, 10], [110, 110], [10, 110]], dtype=np.float32)
        self.assertAlmostEqual(polygon_area(square), 10000.0, places=2)
        pts = simplify_polygon(square, 640, 360)
        self.assertIsNotNone(pts)
        self.assertEqual(len(pts), 4)
        # Degenerate (< 3 pts) rejected
        self.assertIsNone(simplify_polygon(np.array([[10, 10], [20, 20]], dtype=np.float32), 640, 360))

    def test_yolo_seg_line_normalized_and_clamped(self):
        square = np.array([[0, 0], [320, 0], [320, 180], [0, 180]], dtype=np.float32)
        line = polygon_to_yolo_seg_line(6, square, 640, 360)
        parts = line.split()
        self.assertEqual(parts[0], "6")
        self.assertEqual(len(parts), 9)  # cls + 4*(x,y)
        self.assertAlmostEqual(float(parts[3]), 0.5, places=5)
        self.assertAlmostEqual(float(parts[6]), 0.5, places=5)

    def test_coco_annotation_and_categories(self):
        cats = coco_categories()
        self.assertEqual(len(cats), len(FUSED_ID_TO_NAME))
        self.assertEqual(cats[6], {"id": 7, "name": "auto_rickshaw", "supercategory": "road_user"})
        square = np.array([[10, 20], [110, 20], [110, 120], [10, 120]], dtype=np.float32)
        ann = polygon_to_coco_annotation(ann_id=42, image_id=3, cls_id=6, pts=square)
        self.assertEqual(ann["category_id"], 7)
        self.assertEqual(ann["bbox"], [10.0, 20.0, 100.0, 100.0])
        self.assertAlmostEqual(ann["area"], 10000.0, places=2)
        self.assertEqual(ann["iscrowd"], 0)
        self.assertEqual(len(ann["segmentation"][0]), 8)

    def test_write_seg_dataset_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            yp = write_seg_dataset_yaml(Path(tmp))
            data = yaml.safe_load(yp.read_text(encoding="utf-8"))
            self.assertEqual(data["names"], FUSED_ID_TO_NAME)
            self.assertEqual(data["train"], "images/train")
            self.assertEqual(data["test"], "images/test")

    def test_module_defers_ml_imports(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("ultralytics", sys.modules)


if __name__ == "__main__":
    unittest.main()
