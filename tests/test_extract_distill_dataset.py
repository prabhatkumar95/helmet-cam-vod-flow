"""Unit tests for src/training/extract_distill_dataset.py (T12).

Pure-CPU, GPU-free: the module keeps `torch`/`ultralytics` strictly lazy inside
Stage B and `cv2` lazy inside Stage A, so importing it and running these tests
must never load any GPU library. Mirrors the repo-root sys.path convention used
by tests/test_fused_tracker.py.
"""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.features.fused_tracker import FUSED_ID_TO_NAME
from src.training import extract_distill_dataset as edd

NO_MASK = 10**9  # effectively-disabled bottom mask


class TestDetsToYoloLines(unittest.TestCase):
    """dets_to_yolo_lines: normalization math, class mapping, masks, clamping."""

    def test_normalization_math_and_auto_rickshaw_maps_to_6(self):
        dets = [
            {"class": "auto_rickshaw", "conf": 0.9, "xyxy": [100, 50, 300, 150]},
            {"class": "person", "conf": 0.8, "xyxy": [0, 0, 64, 180]},
        ]
        lines = edd.dets_to_yolo_lines(dets, 640, 360, NO_MASK)
        # cx=200/640, cy=100/360, w=200/640, h=100/360 ; auto_rickshaw -> class 6
        self.assertEqual(lines[0], "6 0.312500 0.277778 0.312500 0.277778")
        # person [0,0,64,180] -> cx=32/640, cy=90/360, w=64/640, h=180/360
        self.assertEqual(lines[1], "0 0.050000 0.250000 0.100000 0.500000")

    def test_bottom_mask_drops_boxes_with_top_at_or_below_mask(self):
        dets = [
            {"class": "person", "conf": 0.9, "xyxy": [10, 294.9, 50, 320]},  # 294.9 < 295 -> keep
            {"class": "car", "conf": 0.9, "xyxy": [10, 295.0, 50, 320]},     # 295 >= 295 -> drop
        ]
        lines = edd.dets_to_yolo_lines(dets, 640, 360, 295)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("0 "))

    def test_degenerate_boxes_and_unknown_classes_skipped(self):
        dets = [
            {"class": "person", "conf": 0.9, "xyxy": [10, 10, 11, 100]},          # w == 1 -> skip
            {"class": "person", "conf": 0.9, "xyxy": [10, 10, 100, 11]},          # h == 1 -> skip
            {"class": "fire_hydrant", "conf": 0.9, "xyxy": [10, 10, 100, 100]},   # unknown -> skip
        ]
        self.assertEqual(edd.dets_to_yolo_lines(dets, 640, 360, NO_MASK), [])

    def test_out_of_bounds_boxes_clamped_to_full_frame(self):
        dets = [{"class": "cow", "conf": 0.7, "xyxy": [-50, -20, 700, 400]}]
        lines = edd.dets_to_yolo_lines(dets, 640, 360, NO_MASK)
        self.assertEqual(lines, ["8 0.500000 0.500000 1.000000 1.000000"])
        parts = lines[0].split()
        self.assertEqual(len(parts), 5)
        for v in parts[1:]:
            f = float(v)
            self.assertGreaterEqual(f, 0.0)
            self.assertLessEqual(f, 1.0)

    def test_filter_ego_speedo_drops_wide_bottom_box_keeps_rickshaw(self):
        dets = [
            # Normal foreground auto_rickshaw, well above the bottom -> kept.
            {"class": "auto_rickshaw", "conf": 0.9, "xyxy": [200, 80, 360, 240]},
            # Wide bottom-touching ego speedometer box in a 640x360 frame
            # (y2 >= 0.96*h, w >= 0.35*w_img, cy >= 0.78*h) -> dropped.
            {"class": "car", "conf": 0.9, "xyxy": [120, 260, 520, 358]},
        ]
        kept = edd.dets_to_yolo_lines(dets, 640, 360, NO_MASK, filter_ego_speedo=True)
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].startswith("6 "))  # auto_rickshaw -> class 6
        # Default (filter off) keeps both boxes: backward-compatible signature.
        unfiltered = edd.dets_to_yolo_lines(dets, 640, 360, NO_MASK)
        self.assertEqual(len(unfiltered), 2)


class TestDatasetYaml(unittest.TestCase):
    """write_dataset_yaml: hand-written YAML round-trips through yaml.safe_load."""

    def test_yaml_round_trip_matches_fused_classes(self):
        import yaml  # lazy: only needed for this test

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ds"
            yaml_path = edd.write_dataset_yaml(out_dir)
            self.assertTrue(yaml_path.exists())
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            self.assertEqual(data["path"], str(out_dir))
            self.assertEqual(data["train"], "images/train")
            self.assertEqual(data["val"], "images/val")
            self.assertEqual(data["test"], "images/test")
            # int keys, exact fused 10-class mapping
            self.assertEqual(data["names"], FUSED_ID_TO_NAME)


class TestSplitSelectionAndOverlap(unittest.TestCase):
    """Leak-free date overlap + deterministic stratified clip selection."""

    @staticmethod
    def _rows(split_dates):
        return {split: [{"ride_date": d} for d in dates] for split, dates in split_dates.items()}

    def test_zero_date_overlap_pass_and_raise(self):
        rows = self._rows({
            "train": ["01-Jan-2024", "02-Jan-2024"],
            "val": ["03-Jan-2024"],
            "test": ["04-Jan-2024"],
        })
        edd.assert_zero_date_overlap(rows)  # must not raise
        rows["test"].append({"ride_date": "02-Jan-2024"})
        with self.assertRaises(ValueError) as ctx:
            edd.assert_zero_date_overlap(rows)
        msg = str(ctx.exception)
        self.assertIn("train", msg)
        self.assertIn("test", msg)
        self.assertIn("02-Jan-2024", msg)  # sample overlapping date

    def test_stratified_selection_covers_minority_strata_and_is_deterministic(self):
        traffic_cycle = ["low_traffic", "zero_traffic", "high_traffic"]
        rows = []
        for i in range(100):
            rows.append({"video_path": f"day_{i}.mp4", "light_cond": "day",
                         "traffic_cond": traffic_cycle[i % 3]})
        for i in range(20):
            rows.append({"video_path": f"night_{i}.mp4", "light_cond": "night",
                         "traffic_cond": traffic_cycle[i % 3]})
        for i in range(10):
            rows.append({"video_path": f"twilight_{i}.mp4", "light_cond": "twilight",
                         "traffic_cond": traffic_cycle[i % 3]})

        sel = edd.select_stratified_rows(rows, 30, seed=42)
        self.assertEqual(len(sel), 30)
        lights = {r["light_cond"] for r in sel}
        self.assertIn("night", lights)      # minority strata must survive the cap
        self.assertIn("twilight", lights)

        # Same seed -> identical selection order.
        sel2 = edd.select_stratified_rows(rows, 30, seed=42)
        self.assertEqual([r["video_path"] for r in sel], [r["video_path"] for r in sel2])

        # cap <= 0 or >= len(rows) -> all rows returned.
        self.assertEqual(len(edd.select_stratified_rows(rows, 0, 42)), len(rows))
        self.assertEqual(len(edd.select_stratified_rows(rows, 10 ** 6, 42)), len(rows))


class TestNoGpuImports(unittest.TestCase):
    """Importing the module (and every dry-run path) must pull zero GPU libs."""

    def test_module_import_pulls_no_torch_or_ultralytics(self):
        leaked = [m for m in ("torch", "ultralytics") if m in sys.modules]
        if not leaked:
            self.assertNotIn("torch", sys.modules)
            self.assertNotIn("ultralytics", sys.modules)
        else:
            # Unrelated test modules may already have imported them in-process;
            # verify the leak-free property in a fresh subprocess instead.
            code = (
                "import sys; "
                f"sys.path.insert(0, {REPO_ROOT!r}); "
                "import src.training.extract_distill_dataset; "
                "assert 'torch' not in sys.modules, 'torch leaked on import'; "
                "assert 'ultralytics' not in sys.modules, 'ultralytics leaked on import'; "
                "print('OK')"
            )
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
            )
            self.assertEqual(out.returncode, 0, out.stderr)


class TestDryRun(unittest.TestCase):
    """--dry-run prints the plan, returns 0, and writes nothing."""

    @staticmethod
    def _write_synthetic_splits(root: Path) -> Path:
        import csv

        splits_dir = root / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        fieldnames = ["video_path", "ride_date", "light_cond", "traffic_cond", "duration_sec"]
        split_rows = {
            "train": [
                {"video_path": "t1.mp4", "ride_date": "01-Jan-2024", "light_cond": "day", "traffic_cond": "low_traffic", "duration_sec": 30},
                {"video_path": "t2.mp4", "ride_date": "01-Jan-2024", "light_cond": "night", "traffic_cond": "high_traffic", "duration_sec": 30},
            ],
            "val": [
                {"video_path": "v1.mp4", "ride_date": "02-Jan-2024", "light_cond": "day", "traffic_cond": "low_traffic", "duration_sec": 30},
            ],
            "test": [
                {"video_path": "e1.mp4", "ride_date": "03-Jan-2024", "light_cond": "twilight", "traffic_cond": "low_traffic", "duration_sec": 30},
            ],
        }
        for split, rows in split_rows.items():
            with open(splits_dir / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        return splits_dir

    def test_dry_run_returns_zero_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            splits_dir = self._write_synthetic_splits(Path(td))
            out_dir = Path(td) / "distill_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = edd.main(["--dry-run", "--split-csv-dir", str(splits_dir),
                               "--out-dir", str(out_dir), "--max-clips-per-split", "5"])
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())
            text = buf.getvalue()
            self.assertIn("dry-run", text)
            self.assertIn("OK", text)  # date-overlap line

    def test_dry_run_splits_train_only_prints_train_selection(self):
        with tempfile.TemporaryDirectory() as td:
            splits_dir = self._write_synthetic_splits(Path(td))
            out_dir = Path(td) / "distill_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = edd.main(["--dry-run", "--split-csv-dir", str(splits_dir),
                               "--out-dir", str(out_dir), "--splits", "train",
                               "--workers", "4", "--max-clips-per-split", "5"])
            self.assertEqual(rc, 0)
            self.assertFalse(out_dir.exists())  # dry-run writes nothing
            text = buf.getvalue()
            self.assertIn("train:", text)  # train appears in the selection
            self.assertNotIn("val:", text)  # val/test must not be selected
            self.assertNotIn("test:", text)
            self.assertIn("stage-a-workers=4", text)


if __name__ == "__main__":
    unittest.main()