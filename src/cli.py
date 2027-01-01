"""
`helmet-hud` command-line entry point (`python -m src.cli`).

Renders the helmet-cam Rider HUD (approx. 360 surround / fast monocular BEV /
2x2 portfolio showcase) for any local video file, or a zero-weight
`--synthetic-smoke` sequence that exercises the full stack on CPU with a
lightweight mock `detector_fn` (no torch/ultralytics imports at all).

Heavy ML imports stay lazy: this module only imports cv2/numpy + the
ML-free perception stack, and `HelmetPerceptionPipeline` only loads neural
networks when no detector mock is injected (real `--video` runs).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.pipeline import HelmetPerceptionPipeline, PerceptionConfig
from src.utils.io import resolve_ffmpeg_bin
from src.visualization.bev_renderer import render_surround_360_hud, render_tesla_bev_panel

SMOKE_MAX_FRAMES = 30  # `--synthetic-smoke` renders a short fixed on-the-fly sequence


# ---------------------------------------------------------------------------
# Synthetic moving-traffic source (zero weights / zero GPU)
# ---------------------------------------------------------------------------


class SyntheticTrafficSource:
    """Deterministic synthetic moving-traffic frames + matching detector boxes.

    A motorcycle+rider approaches while an auto-rickshaw crosses; boxes are
    drawn into each frame so PyrLK ego-motion sees real texture features, and
    the paired `dets()` mock feeds the same geometry to the pipeline's tracker.
    """

    def __init__(self, n_frames: int, pw: int = 640, ph: int = 360):
        self.n_frames = int(n_frames)
        self.pw, self.ph = int(pw), int(ph)
        rng = np.random.default_rng(7)
        canvas = rng.integers(0, 255, (2400, 2400, 3), dtype=np.uint8)
        self.canvas = cv2.GaussianBlur(canvas, (7, 7), 2.0)

    def dets(self, k: int) -> List[dict]:
        """Mock detection boxes for frame k (bounded motion keeps boxes on-screen)."""
        kk = min(k, 45)
        bw, bh = 120.0 + 4.0 * kk, 100.0 + 3.0 * kk
        bx1, by1 = 330.0 - bw / 2.0, 240.0 - bh / 2.0
        bx2, by2 = bx1 + bw, by1 + bh
        rider = [bx1 + 0.15 * bw, by1 - 0.30 * bh, bx2 - 0.15 * bw, by1 + 0.75 * bh]
        rx1 = 560.0 - 12.0 * kk
        return [
            {"class": "motorcycle", "conf": 0.90, "xyxy": [bx1, by1, bx2, by2]},
            {"class": "person", "conf": 0.85, "xyxy": rider},
            {"class": "auto_rickshaw", "conf": 0.80, "xyxy": [rx1, 205.0, rx1 + 95.0, 280.0]},
        ]

    def frames(self) -> Iterator[np.ndarray]:
        for k in range(self.n_frames):
            oy = (3 * k) % max(1, self.canvas.shape[0] - self.ph)
            ox = (8 * k) % max(1, self.canvas.shape[1] - self.pw)
            frame = self.canvas[oy : oy + self.ph, ox : ox + self.pw].copy()
            for d in self.dets(k):
                x1, y1, x2, y2 = (int(round(v)) for v in d["xyxy"])
                color = (0, 255, 255) if d["class"] == "person" else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            yield frame


def _video_frame_iter(video_path: str, n_frames: int) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    try:
        for _ in range(int(n_frames)):
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Output writers: cv2 VideoWriter (mp4v) or ffmpeg pipe (H.264)
# ---------------------------------------------------------------------------


def _open_h264_writer(out_path: Path, width: int, height: int, fps: int):
    cmd = [
        resolve_ffmpeg_bin(),
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-crf", "23", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


class FrameWriter:
    """Unified frame sink: `cv2.VideoWriter` (mp4v) or an ffmpeg H.264 stdin pipe."""

    def __init__(self, out_path: Path, width: int, height: int, fps: int, h264: bool):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = None
        self._writer = None
        if h264:
            self._proc = _open_h264_writer(out_path, width, height, fps)
        else:
            self._writer = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
            except BrokenPipeError:
                # ffmpeg died (e.g., missing encoder); close() surfaces the
                # nonzero exit code as a single clean error.
                pass
        else:
            self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdin.close()
            rc = self._proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg H.264 encode failed (exit code {rc})")
        elif self._writer is not None:
            self._writer.release()


# ---------------------------------------------------------------------------
# Frame rendering per --mode
# ---------------------------------------------------------------------------


def _render_showcase_2x2(res, pw: int, ph: int, hdr_h: int = 28) -> np.ndarray:
    """Crisp 2x2 grid: RGB | EMA heatmap | Fast BEV | 360 Focus Bubble."""
    ema_up = cv2.resize(res.ema_heatmap_low, (pw, ph), interpolation=cv2.INTER_LINEAR)
    hm_u8 = np.clip(ema_up / max(float(ema_up.max()), 1e-8) * 255.0, 0, 255).astype(np.uint8)
    pane_hm = cv2.addWeighted(
        res.bgr, 0.48, cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO), 0.52, 0
    )
    pane_bev = render_tesla_bev_panel(
        pw, ph, res.flat_actors, res.ego_regime, res.traffic_regime,
        focus_com_x_norm=res.focus_x_norm,
        badge_text="FAST FLAT-GROUND BEV (CLI)",
    )
    pane_360 = render_surround_360_hud(
        pw, ph, res.focus_360_actors, res.ego_regime, res.traffic_regime,
        focus_com_x_norm=res.focus_x_norm, warning_state=res.warning_state,
        max_fwd_m=18.0, max_rear_m=7.0, max_lat_m=8.0,
    )

    canvas = np.full(((ph + hdr_h) * 2, pw * 2, 3), (20, 16, 14), dtype=np.uint8)
    titles = [
        (0, 0, "1. HELMET-CAM RGB", (230, 232, 235)),
        (pw, 0, "2. EMA FOCUS-DIRECTION HEATMAP (160x90)", (255, 210, 110)),
        (0, ph + hdr_h, "3. FAST SURROUND BEV (FLAT-GROUND)", (170, 230, 190)),
        (pw, ph + hdr_h, "4. 360 RIDER FOCUS BUBBLE (3-TIER WARNINGS)", (150, 220, 255)),
    ]
    for tx, ty, txt, tcol in titles:
        cv2.rectangle(canvas, (tx, ty), (tx + pw, ty + hdr_h), (26, 22, 20), -1)
        cv2.putText(canvas, txt, (tx + 10, ty + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv2.LINE_AA)

    canvas[hdr_h : hdr_h + ph, 0:pw] = res.bgr
    canvas[hdr_h : hdr_h + ph, pw : pw * 2] = pane_hm
    canvas[hdr_h * 2 + ph :, 0:pw] = pane_bev
    canvas[hdr_h * 2 + ph :, pw : pw * 2] = pane_360
    return canvas


def _render_frame(mode: str, res, pw: int, ph: int) -> np.ndarray:
    if mode == "bev":
        return render_tesla_bev_panel(
            pw, ph, res.flat_actors, res.ego_regime, res.traffic_regime,
            focus_com_x_norm=res.focus_x_norm,
            badge_text="FAST FLAT-GROUND BEV (CLI)",
        )
    if mode == "showcase_2x2":
        return _render_showcase_2x2(res, pw, ph)
    return render_surround_360_hud(
        pw, ph, res.all_360_actors, res.ego_regime, res.traffic_regime,
        focus_com_x_norm=res.focus_x_norm, warning_state=res.warning_state,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="helmet-hud",
        description=(
            "Render the helmet-cam Rider Surround HUD (360 / BEV / 2x2 showcase) "
            "for a local video, or run a zero-weight synthetic CPU smoke render."
        ),
    )
    parser.add_argument("--video", type=str, default=None,
                        help="Local video file to process (runs without candidates.json).")
    parser.add_argument("--synthetic-smoke", action="store_true",
                        help="Generate ~30 synthetic moving-traffic frames on the fly "
                             "with a mock detector_fn and render a real HUD .mp4 "
                             "(zero weights, zero GPU).")
    parser.add_argument("--preset", choices=["fast", "balanced", "teacher"], default="fast")
    parser.add_argument("--mode", choices=["surround360", "bev", "showcase_2x2"], default="surround360")
    parser.add_argument("--out", type=str, default="runs/cli_demo/output_hud.mp4")
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--blur-privacy", action="store_true",
                        help="Blur faces/plates (Haar cascades only; zero extra VRAM).")
    parser.add_argument("--h264", action="store_true",
                        help="Encode H.264 via ffmpeg (resolve_ffmpeg_bin) instead of mp4v.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.video and not args.synthetic_smoke:
        parser.error("provide --video <path> or --synthetic-smoke")
    if args.video and args.synthetic_smoke:
        parser.error("--video and --synthetic-smoke are mutually exclusive")
    if args.fps <= 0:
        parser.error("--fps must be a positive integer")

    cfg = PerceptionConfig(preset=args.preset, fps=float(args.fps), device=args.device)
    pw, ph = cfg.proc_size

    if args.synthetic_smoke:
        n_frames = max(1, min(int(round(args.max_seconds * args.fps)), SMOKE_MAX_FRAMES))
        source = SyntheticTrafficSource(n_frames, pw, ph)
        state = {"i": 0}

        def detector_fn(frame):  # lightweight mock: zero ML imports, zero weights
            dets = source.dets(state["i"])
            state["i"] += 1
            return dets

        pipeline = HelmetPerceptionPipeline(cfg, detector_fn=detector_fn)
        frame_iter = source.frames()
    else:
        pipeline = HelmetPerceptionPipeline(cfg)  # real models load lazily inside
        frame_iter = _video_frame_iter(args.video, max(1, int(round(args.max_seconds * args.fps))))

    anonymizer = None
    if args.blur_privacy:
        from src.features.privacy_blur import FacePlateAnonymizer

        anonymizer = FacePlateAnonymizer(use_world=False)  # Haar-only: zero extra VRAM

    if args.mode == "showcase_2x2":
        writer_w, writer_h = pw * 2, (ph + 28) * 2
    else:
        writer_w, writer_h = pw, ph  # render_*_panel/HUD canvases carry no header strip
    writer = FrameWriter(Path(args.out), writer_w, writer_h, args.fps, args.h264)
    tier_counts = {}
    frames_written = 0
    t_start = time.perf_counter()
    try:
        for frame in frame_iter:
            res = pipeline.step(frame)
            if anonymizer is not None:
                res.bgr, _ = anonymizer.anonymize(res.bgr)
            canvas = _render_frame(args.mode, res, pw, ph)
            writer.write(canvas)
            frames_written += 1
            tier = int(res.warning_state.tier)
            tier_counts[tier] = tier_counts.get(tier, 0) + 1
    finally:
        writer.close()

    elapsed_s = max(time.perf_counter() - t_start, 1e-6)
    summary = {
        "frames": frames_written,
        "mean_fps": round(frames_written / elapsed_s, 2),
        "warning_tiers": {f"tier_{t}": int(c) for t, c in sorted(tier_counts.items())},
        "out_path": str(args.out),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
