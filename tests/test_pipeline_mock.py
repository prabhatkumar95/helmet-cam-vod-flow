"""Pure-CPU mock tests for the T04 unified perception pipeline (+ T13 student distillation helpers).

Injects `detector_fn`/`world_fn`/`depth_fn` mocks so the whole stack
(ego -> fuse/track -> BEV -> attention -> 360 memory) runs with zero
torch/ultralytics/transformers imports and no weight downloads. Also covers
the 10-class Indian student detection helper and the T13 training-plan CLI
(`src/training/train_indian_student.py`), which must stay GPU-import-free.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.features.fused_tracker import FUSED_CLASSES
from src.features.pipeline import (
    VALID_PRESETS, FrameResult, HelmetPerceptionPipeline, PerceptionConfig,
    _is_indian_10cls_model)
from src.training.train_indian_student import (
    build_train_kwargs, estimate_vram_gb, main as train_main)

ML_MODULES = ("torch", "torchvision", "ultralytics", "transformers")


def _make_texture_canvas(seed: int = 7, size: int = 1600) -> np.ndarray:
    """Deterministic textured canvas so PyrLK ego-motion has real features."""
    canvas = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.GaussianBlur(canvas, (7, 7), 2.0)


def _mock_boxes(k: int):
    """Motorcycle + riding person + auto-rickshaw, drifting slowly with frame k.

    Rider geometry satisfies `merge_rider_with_twowheeler` (full horizontal
    overlap, top above bike top + 0.35*bh, bottom seated inside bike span),
    and every box keeps y1 < bottom_mask_y (295) so it survives packing.
    """
    bw, bh = 120.0 + 8.0 * k, 100.0 + 7.0 * k
    bx1, by1 = 330.0 - bw / 2.0, 240.0 - bh / 2.0
    bx2, by2 = bx1 + bw, by1 + bh
    rider = [bx1 + 0.15 * bw, by1 - 0.30 * bh, bx2 - 0.15 * bw, by1 + 0.75 * bh]
    rx1 = 560.0 - 45.0 * k
    return [
        {"class": "motorcycle", "conf": 0.90, "xyxy": [bx1, by1, bx2, by2]},
        {"class": "person", "conf": 0.85, "xyxy": rider},
        {"class": "auto_rickshaw", "conf": 0.80, "xyxy": [rx1, 205.0, rx1 + 95.0, 280.0]},
    ]


def _synthetic_frame(canvas: np.ndarray, k: int, dets) -> np.ndarray:
    """Cropped noisy frame (global pan/scroll motion) with detection boxes drawn."""
    frame = canvas[3 * k:3 * k + 360, 8 * k:8 * k + 640].copy()
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d["xyxy"])
        color = (0, 255, 255) if d["class"] == "person" else (255, 0, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    return frame


def _pair_frames(canvas: np.ndarray, n: int):
    return [(_mock_boxes(k), _synthetic_frame(canvas, k, _mock_boxes(k))) for k in range(n)]


def _queued_detector(pairs):
    """Detector mock that serves precomputed dets in step order (one call/step)."""
    state = {"i": 0}

    def det(frame):
        dets = pairs[state["i"]][0]
        state["i"] += 1
        return dets

    return det


class PipelineMockTest(unittest.TestCase):

    def setUp(self):
        self.canvas = _make_texture_canvas()

    def test_mock_mode_imports_no_ml_libraries(self):
        pipe = HelmetPerceptionPipeline(PerceptionConfig(), detector_fn=lambda frame: [])
        for i in range(3):
            pipe.step(self.canvas[3 * i:3 * i + 360, 8 * i:8 * i + 640].copy())
        self.assertIsNone(pipe.model)  # no weights ever loaded in mock mode
        for mod in ML_MODULES:
            self.assertNotIn(mod, sys.modules)

    def test_merge_riders_true_merges_person_into_motorcycle(self):
        pairs = _pair_frames(self.canvas, 5)
        pipe = HelmetPerceptionPipeline(PerceptionConfig(merge_riders=True),
                                        detector_fn=_queued_detector(pairs))
        merged = [pipe.step(frame) for _, frame in pairs]
        # merged run: rider folded into the motorcycle union box -> no person actors
        self.assertEqual(sum(1 for r in merged for a in r.flat_actors if a["cls_name"] == "person"), 0)
        self.assertTrue(all(len(r.flat_actors) == 2 for r in merged))

        pairs = _pair_frames(self.canvas, 5)
        pipe = HelmetPerceptionPipeline(PerceptionConfig(merge_riders=False),
                                        detector_fn=_queued_detector(pairs))
        unmerged = [pipe.step(frame) for _, frame in pairs]
        # backwards-compatible run: person survives as its own track
        person_tracks = sum(1 for r in unmerged for a in r.flat_actors if a["cls_name"] == "person")
        self.assertGreater(person_tracks, 0)
        self.assertTrue(all(len(r.flat_actors) == 3 for r in unmerged))

    def test_frame_and_heatmap_shapes(self):
        pipe = HelmetPerceptionPipeline(PerceptionConfig(), detector_fn=lambda frame: _mock_boxes(0))
        res = pipe.step(self.canvas[0:360, 0:640].copy())
        self.assertIsInstance(res, FrameResult)
        self.assertEqual(res.bgr.shape, (360, 640, 3))
        self.assertEqual(res.ema_heatmap_low.shape, (90, 160))
        # wrong-size input frames are resized to proc_size before processing
        res2 = pipe.step(np.zeros((480, 854, 3), dtype=np.uint8))
        self.assertEqual(res2.bgr.shape, (360, 640, 3))
        self.assertEqual(res2.ema_heatmap_low.shape, (90, 160))

    def test_stage_ms_non_negative_floats(self):
        pairs = _pair_frames(self.canvas, 3)
        pipe = HelmetPerceptionPipeline(PerceptionConfig(), detector_fn=_queued_detector(pairs))
        expected = {"ego", "detect", "fuse_track", "bev_project", "attention", "memory360", "total"}
        for _, frame in pairs:
            res = pipe.step(frame)
            self.assertEqual(set(res.stage_ms), expected)
            for name, val in res.stage_ms.items():
                self.assertIsInstance(val, float, msg=f"stage {name} is not float")
                self.assertGreaterEqual(val, 0.0, msg=f"stage {name} is negative")

    def test_reset_clip_state_clears_state_without_model_reload(self):
        calls = {"n": 0}

        def det(frame):
            calls["n"] += 1
            return _mock_boxes(0)

        pipe = HelmetPerceptionPipeline(PerceptionConfig(), detector_fn=det)
        frame = self.canvas[0:360, 0:640].copy()
        pipe.step(frame)
        pipe.step(frame)
        self.assertEqual(pipe.frame_idx, 2)
        self.assertEqual(calls["n"], 2)
        self.assertTrue(pipe.track_buf.tracks)
        self.assertTrue(pipe.memory._items)
        self.assertIsNotNone(pipe.prev_gray)

        def boom():
            raise AssertionError("_load_models must not run during reset")

        pipe._load_models = boom
        pipe.reset_clip_state()
        self.assertEqual(pipe.frame_idx, 0)
        self.assertIsNone(pipe.prev_gray)
        self.assertEqual(pipe.cached_world_dets, [])
        self.assertIsNone(pipe.cached_depth)
        self.assertEqual(pipe.track_buf.tracks, {})
        self.assertEqual(pipe.memory._items, {})
        self.assertIsNone(pipe.model)  # no network was (re)loaded
        res = pipe.step(frame)
        self.assertEqual(calls["n"], 3)  # same injected detector fn reused, not re-initialized
        self.assertEqual(pipe.frame_idx, 1)
        self.assertTrue(res.flat_actors)

    def test_invalid_preset_raises_value_error(self):
        for bad in ("xx", "FAST", "Fast", ""):
            with self.assertRaises(ValueError, msg=f"preset {bad!r} accepted"):
                HelmetPerceptionPipeline(PerceptionConfig(preset=bad), detector_fn=lambda frame: [])
        for good in VALID_PRESETS:  # valid presets construct fine with mocks (no ML load)
            pipe = HelmetPerceptionPipeline(PerceptionConfig(preset=good), detector_fn=lambda frame: [])
            self.assertIsNone(pipe.model)

    def test_world_and_depth_strides_respected(self):
        pairs = _pair_frames(self.canvas, 9)
        counts = {"world": 0, "depth": 0}

        def world_fn(frame):
            counts["world"] += 1
            return []

        def depth_fn(frame):
            counts["depth"] += 1
            return np.full((90, 160), 12.0, dtype=np.float32)

        pipe = HelmetPerceptionPipeline(PerceptionConfig(world_stride=3, depth_stride=3),
                                        detector_fn=_queued_detector(pairs),
                                        world_fn=world_fn, depth_fn=depth_fn)
        results = [pipe.step(frame) for _, frame in pairs]
        self.assertEqual(counts["world"], 3)  # frames 0, 3, 6
        self.assertEqual(counts["depth"], 3)
        self.assertTrue(results[-1].depth_actors)  # depth cache alive on off-stride frames
        self.assertTrue(all(a["fwd_m"] > 0.0 for a in results[-1].depth_actors))

    def test_fast_preset_keeps_auto_rickshaw_and_merges_rider_without_world_model(self):
        # T13: single-student flow — auto_rickshaw survives fusion/tracking, the riding
        # person is merged into the motorcycle, and world_fn stays None the whole time.
        pairs = _pair_frames(self.canvas, 5)
        pipe = HelmetPerceptionPipeline(PerceptionConfig(preset="fast", merge_riders=True),
                                        detector_fn=_queued_detector(pairs),
                                        world_fn=None)
        self.assertIsNone(pipe.world_model)
        results = [pipe.step(frame) for _, frame in pairs]
        for res in results:
            flat_names = {a["cls_name"] for a in res.flat_actors}
            state_names = {st.cls_name for st in res.active_states}
            self.assertIn("auto_rickshaw", flat_names)  # non-COCO class preserved end-to-end
            self.assertIn("motorcycle", flat_names)
            self.assertNotIn("person", flat_names)      # rider folded into the motorcycle
            self.assertIn("auto_rickshaw", state_names)  # tracked, not just detected
            self.assertEqual(len(res.flat_actors), 2)   # motorcycle(+rider) + auto_rickshaw
        # world model was never invoked (no cached world dets on any frame)
        self.assertEqual(pipe.cached_world_dets, [])


class IndianStudent10ClsModelTest(unittest.TestCase):
    """T13: `_is_indian_10cls_model` detection for dict/list `.names` maps."""

    def test_detects_student_dict_and_list_names(self):
        student_dict = SimpleNamespace(names=dict(enumerate(FUSED_CLASSES)))
        student_list = SimpleNamespace(names=list(FUSED_CLASSES))
        self.assertTrue(_is_indian_10cls_model(student_dict))
        self.assertTrue(_is_indian_10cls_model(student_list))
        self.assertIn("auto_rickshaw", student_dict.names.values())

    def test_rejects_coco_names(self):
        coco_dict = SimpleNamespace(names={0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
                                           4: "airplane", 5: "bus", 6: "train"})
        coco_list = SimpleNamespace(names=["person", "bicycle", "car", "motorcycle", "bus", "truck"])
        self.assertFalse(_is_indian_10cls_model(coco_dict))
        self.assertFalse(_is_indian_10cls_model(coco_list))

    def test_handles_missing_or_odd_names(self):
        self.assertFalse(_is_indian_10cls_model(SimpleNamespace(names=None)))
        self.assertFalse(_is_indian_10cls_model(SimpleNamespace(names={})))
        self.assertFalse(_is_indian_10cls_model(object()))  # no `.names` attribute at all


class IndianStudentTrainTest(unittest.TestCase):
    """T13: `build_train_kwargs` defaults + CPU-only `--dry-run` CLI (zero ML imports)."""

    def test_build_train_kwargs_defaults(self):
        kw = build_train_kwargs(Path("data/cache/distill_indian_10cls/indian_helmet_10cls.yaml"),
                                Path("runs/indian_student"))
        self.assertEqual(kw["data"], "data/cache/distill_indian_10cls/indian_helmet_10cls.yaml")
        self.assertEqual(kw["project"], "runs/indian_student")
        self.assertEqual(kw["name"], "train")
        self.assertTrue(kw["exist_ok"])
        self.assertEqual(kw["epochs"], 25)
        self.assertEqual(kw["batch"], 16)
        self.assertEqual(kw["imgsz"], 640)
        self.assertEqual(kw["workers"], 4)
        self.assertEqual(kw["patience"], 6)
        self.assertEqual(kw["device"], "0")
        self.assertTrue(kw["amp"])
        self.assertTrue(kw["cos_lr"])
        self.assertEqual(kw["close_mosaic"], 5)
        self.assertFalse(kw["cache"])
        self.assertEqual(kw["seed"], 42)
        self.assertTrue(kw["deterministic"])

    def test_estimate_vram_gb_scales_transparently(self):
        base = estimate_vram_gb("yolo11s.pt", 16, 640)
        self.assertAlmostEqual(base, 4.8, delta=0.05)  # anchor
        self.assertLess(estimate_vram_gb("yolo11n.pt", 16, 640), base)  # nano is lighter
        self.assertAlmostEqual(estimate_vram_gb("yolo11s.pt", 32, 640), 2.0 * base, delta=0.05)
        self.assertAlmostEqual(estimate_vram_gb("yolo11s.pt", 16, 320), base / 4.0, delta=0.05)

    def test_train_module_defers_ml_imports(self):
        from src.training import train_indian_student as tis
        for mod in ML_MODULES:
            self.assertNotIn(mod, vars(tis))  # no module-level torch/ultralytics binding

    def test_dry_run_prints_plan_and_exits_zero_without_ml_imports(self):
        with tempfile.TemporaryDirectory() as td:
            argv = ["--dry-run", "--out-dir", str(Path(td) / "runs"),
                    "--base-model", "yolo11n.pt", "--batch", "8"]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = train_main(argv)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        plan = json.loads(out[out.index("{"):out.rindex("}") + 1])
        self.assertEqual(plan["mode"], "dry-run")
        self.assertEqual(plan["train_kwargs"]["batch"], 8)
        self.assertEqual(plan["train_kwargs"]["amp"], True)
        self.assertAlmostEqual(plan["estimated_vram_gb"],
                               estimate_vram_gb("yolo11n.pt", 8, 640), places=2)
        self.assertEqual(plan["fused_classes"], FUSED_CLASSES)
        for mod in ML_MODULES:
            self.assertNotIn(mod, sys.modules)


if __name__ == "__main__":
    unittest.main()
