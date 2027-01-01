"""
Shared IO helpers for resolving external binaries and dataset video paths.

Pure stdlib only (no heavy ML/CV imports) so CLI entrypoints and tests can
import it cheaply.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional, Sequence

# Stale mount prefixes seen in historical manifests, remapped on the fly.
_STALE_MOUNT_PREFIXES = ("/media/prabhat-kumar/Data/", "/mnt/Data/")

# Legacy data root kept as a last-resort fallback for older manifests.
_LEGACY_DATA_ROOT = "/mnt/Data"

_FFMPEG_MISSING_MESSAGE = (
    "ffmpeg not found. Install system ffmpeg, set FFMPEG_BIN, or "
    "`pip install imageio-ffmpeg`."
)


def resolve_ffmpeg_bin(explicit: Optional[str] = None) -> str:
    """Resolve an executable ffmpeg binary.

    Resolution order:
      1. ``explicit`` argument, then the ``FFMPEG_BIN`` environment variable
         (each must exist as a file and be executable).
      2. ``ffmpeg`` found on ``PATH`` via :func:`shutil.which`.
      3. The binary bundled with the ``imageio-ffmpeg`` package, if installed.

    Raises:
        FileNotFoundError: if no usable ffmpeg binary is found.
    """
    for candidate in (explicit, os.environ.get("FFMPEG_BIN")):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

    raise FileNotFoundError(_FFMPEG_MISSING_MESSAGE)


def resolve_video_path(raw_path: str, extra_roots: Optional[Sequence[str]] = None) -> Path:
    """Resolve a manifest video path to an existing file when possible.

    Resolution order:
      1. ``raw_path`` itself, if it already exists.
      2. Candidate roots built from ``extra_roots``, the ``VOD_DATA_ROOT``
         environment variable (colon-separated), and the legacy ``/mnt/Data``
         fallback. For each root, known stale mount prefixes are stripped and
         the ``<ride_date>/<filename>.mp4`` tail is re-attached.
      3. The original ``raw_path``, unchanged, if nothing resolves (missing
         paths pass through so callers can report them).
    """
    original = Path(raw_path)
    if original.exists():
        return original

    roots: List[str] = []
    if extra_roots:
        roots.extend(str(root) for root in extra_roots if root)
    for part in (os.environ.get("VOD_DATA_ROOT") or "").split(":"):
        if part:
            roots.append(part)
    roots.append(_LEGACY_DATA_ROOT)

    # `<ride_date>/<filename>.mp4` tail from the original path.
    ride_tail = Path(original.parent.name) / original.name

    for root in roots:
        root_path = Path(root)
        # Strip known stale mount prefixes and re-attach under this root.
        for prefix in _STALE_MOUNT_PREFIXES:
            if raw_path.startswith(prefix):
                candidate = root_path / raw_path[len(prefix):]
                if candidate.exists():
                    return candidate
        candidate = root_path / ride_tail
        if candidate.exists():
            return candidate

    return original
