"""
Unit tests for src/cli.py (helmet-hud CLI): pure-CPU, zero ML weights.

Covers parser defaults/flag parsing and full `--synthetic-smoke` renders for
all three modes (surround360 / bev / showcase_2x2), each writing a non-empty
.mp4 to a temp dir. Also asserts the CLI never pulls in torch/ultralytics.
"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import cv2

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.cli import SMOKE_MAX_FRAMES, build_parser, main


class TestCliParser(unittest.TestCase):
    def test_defaults(self):
        args = build_parser().parse_args(["--synthetic-smoke"])
        self.assertEqual(args.preset, "fast")
        self.assertEqual(args.mode, "surround360")
        self.assertEqual(args.fps, 15)
        self.assertEqual(args.max_seconds, 15.0)
        self.assertEqual(args.out, "runs/cli_demo/output_hud.mp4")
        self.assertIsNone(args.video)
        self.assertFalse(args.blur_privacy)
        self.assertFalse(args.h264)
        self.assertEqual(args.device, "auto")

    def test_flag_parsing(self):
        args = build_parser().parse_args([
            "--video", "clips/a.mp4",
            "--preset", "balanced",
            "--mode", "bev",
            "--out", "/tmp/x/out.mp4",
            "--max-seconds", "7.5",
            "--fps", "24",
            "--blur-privacy",
            "--h264",
            "--device", "cpu",
        ])
        self.assertEqual(args.video, "clips/a.mp4")
        self.assertEqual(args.preset, "balanced")
        self.assertEqual(args.mode, "bev")
        self.assertEqual(args.out, "/tmp/x/out.mp4")
        self.assertEqual(args.max_seconds, 7.5)
        self.assertEqual(args.fps, 24)
        self.assertTrue(args.blur_privacy)
        self.assertTrue(args.h264)
        self.assertEqual(args.device, "cpu")

    def test_invalid_choice_rejected(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--synthetic-smoke", "--mode", "nope"])


class TestCliMainValidation(unittest.TestCase):
    def test_missing_video_and_smoke_errors(self):
        # Neither --video nor --synthetic-smoke -> clean non-zero parser error
        with self.assertRaises(SystemExit) as ctx:
            main([])
        self.assertNotEqual(ctx.exception.code, 0)

    def test_video_and_smoke_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as ctx:
            main(["--video", "clips/a.mp4", "--synthetic-smoke"])
        self.assertNotEqual(ctx.exception.code, 0)


class TestCliSyntheticSmoke(unittest.TestCase):
    """End-to-end: each mode renders a real, non-empty mp4 on CPU."""

    def _run_smoke(self, mode: str) -> str:
        pw, ph = 640, 360  # PerceptionConfig.proc_size
        exp_h, exp_w = ((ph + 28) * 2, pw * 2) if mode == "showcase_2x2" else (ph, pw)
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / f"smoke_{mode}.mp4")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "--synthetic-smoke",
                    "--mode", mode,
                    "--out", out,
                    "--max-seconds", "1.0",  # ~15 frames; well under SMOKE_MAX_FRAMES
                ])
            self.assertEqual(rc, 0, f"main() exited {rc} for mode={mode}")
            self.assertTrue(os.path.isfile(out) and os.path.getsize(out) > 0,
                            f"no non-empty mp4 written for mode={mode}")
            summary = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertGreater(summary["frames"], 0)
            self.assertGreater(summary["mean_fps"], 0.0)
            self.assertEqual(summary["out_path"], out)
            # The file must actually decode (guards against writer/canvas size
            # mismatches that yield header-only garbage).
            cap = cv2.VideoCapture(out)
            try:
                ok, frame = cap.read()
                self.assertTrue(ok, f"written mp4 has no decodable frame for mode={mode}")
                self.assertEqual(frame.shape[:2], (exp_h, exp_w),
                                 f"unexpected frame size for mode={mode}: {frame.shape}")
            finally:
                cap.release()
            return out

    def test_smoke_surround360(self):
        self._run_smoke("surround360")

    def test_smoke_bev(self):
        self._run_smoke("bev")

    def test_smoke_showcase_2x2(self):
        self._run_smoke("showcase_2x2")

    def test_smoke_writes_parent_dir(self):
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "nested" / "dir" / "hud.mp4")
            with redirect_stdout(io.StringIO()):
                rc = main(["--synthetic-smoke", "--out", out, "--max-seconds", "1.0"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out) and os.path.getsize(out) > 0)

    def test_smoke_frame_cap_and_no_ml_imports(self):
        # Synthetic smoke is bounded and pulls in zero heavy ML libraries.
        self.assertGreater(SMOKE_MAX_FRAMES, 0)
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "capped.mp4")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--synthetic-smoke", "--out", out,
                           "--max-seconds", "60.0"])  # would be 900 frames; capped
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["frames"], SMOKE_MAX_FRAMES)
            for mod in ("torch", "ultralytics", "transformers", "torchvision"):
                self.assertNotIn(mod, sys.modules)


if __name__ == "__main__":
    unittest.main()
