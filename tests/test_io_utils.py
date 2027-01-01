"""
Unit tests for src/utils/io.py (pure-CPU, stdlib-only resolution helpers).
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# Add repo root so `src.*` imports resolve (matches the module's own sys.path setup)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.utils.io import resolve_ffmpeg_bin, resolve_video_path


def _make_executable_file(suffix: str = "-ffmpeg") -> str:
    """Create a temp file marked executable and return its path."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(b"#!/bin/sh\nexit 0\n")
    os.chmod(path, 0o755)
    return path


class TestResolveFfmpegBin(unittest.TestCase):
    """Tests for resolve_ffmpeg_bin resolution order and failure behavior."""

    def test_explicit_executable_argument_is_returned(self):
        """An explicit existing+executable path wins over everything else."""
        exe = _make_executable_file()
        try:
            with mock.patch.dict(os.environ), mock.patch("shutil.which", return_value=None):
                os.environ.pop("FFMPEG_BIN", None)
                self.assertEqual(resolve_ffmpeg_bin(explicit=exe), exe)
        finally:
            os.unlink(exe)

    def test_ffmpeg_bin_env_var_is_returned(self):
        """Falls back to the FFMPEG_BIN environment variable when executable."""
        exe = _make_executable_file()
        try:
            with mock.patch.dict(os.environ, {"FFMPEG_BIN": exe}), \
                 mock.patch("shutil.which", return_value=None):
                self.assertEqual(resolve_ffmpeg_bin(), exe)
        finally:
            os.unlink(exe)

    def test_shutil_which_fallback_is_used(self):
        """Uses shutil.which('ffmpeg') when no explicit path or env var is set."""
        with mock.patch.dict(os.environ), mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            os.environ.pop("FFMPEG_BIN", None)
            self.assertEqual(resolve_ffmpeg_bin(), "/usr/bin/ffmpeg")

    def test_raises_file_not_found_when_nothing_resolves(self):
        """Raises FileNotFoundError when which(), env, and imageio_ffmpeg all fail."""
        # imageio_ffmpeg=None in sys.modules makes `import imageio_ffmpeg` fail.
        with mock.patch.dict(os.environ), \
             mock.patch("shutil.which", return_value=None), \
             mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}):
            os.environ.pop("FFMPEG_BIN", None)
            with self.assertRaises(FileNotFoundError) as ctx:
                resolve_ffmpeg_bin()
        self.assertIn("ffmpeg not found", str(ctx.exception))
        self.assertIn("imageio-ffmpeg", str(ctx.exception))


class TestResolveVideoPath(unittest.TestCase):
    """Tests for resolve_video_path search/remap behavior."""

    def test_existing_path_returned_directly(self):
        """An already-existing path is returned untouched."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            video = Path(tmp_dir) / "ride.mp4"
            video.write_bytes(b"")
            self.assertEqual(resolve_video_path(str(video)), video)

    def test_vod_data_root_tail_resolution(self):
        """Resolves via <ride_date>/<filename>.mp4 tail under VOD_DATA_ROOT."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "2024-01-01").mkdir()
            video = root / "2024-01-01" / "video.mp4"
            video.write_bytes(b"")
            raw = "/some/stale/mount/2024-01-01/video.mp4"
            with mock.patch.dict(os.environ, {"VOD_DATA_ROOT": str(root)}):
                self.assertEqual(resolve_video_path(raw), video)

    def test_stale_mount_prefix_stripping(self):
        """Strips /media/prabhat-kumar/Data/ and /mnt/Data/ prefixes onto search roots."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "rides" / "2024-01-01").mkdir(parents=True)
            video = root / "rides" / "2024-01-01" / "video.mp4"
            video.write_bytes(b"")
            cases = [
                "/media/prabhat-kumar/Data/rides/2024-01-01/video.mp4",
                "/mnt/Data/rides/2024-01-01/video.mp4",
            ]
            with mock.patch.dict(os.environ, {"VOD_DATA_ROOT": str(root)}):
                for raw in cases:
                    with self.subTest(raw=raw):
                        self.assertEqual(resolve_video_path(raw), video)

    def test_missing_path_passes_through_unchanged(self):
        """Gracefully returns the original path when nothing resolves."""
        missing = "/definitely/not/here/2024-01-01/video.mp4"
        with mock.patch.dict(os.environ):
            os.environ.pop("VOD_DATA_ROOT", None)
            result = resolve_video_path(missing)
        self.assertIsInstance(result, Path)
        self.assertEqual(str(result), missing)


if __name__ == "__main__":
    unittest.main()
